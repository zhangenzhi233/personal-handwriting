"""Read black handwriting separately from the blue rules on three photographed pages."""
import json

import cv2
import numpy as np
from PIL import Image
from numpy.lib.stride_tricks import sliding_window_view

from ink_samples import OLD, ROOT, STUDY, clean, image_for

LAB=ROOT/"round7"
W,PITCH,N=1066,64,19
# Header/footer endpoints of each page in its own photo.
ENDPOINTS={
    "blank":((107,292,1161,309),(52,1622,1160,1597)),
    "page1":((115,242,1149,300),(82,1549,1139,1528)),
    "page2":((128,279,1186,338),(58,1609,1191,1607)),
    "page3":((127,276,1173,313),(55,1587,1160,1568))}


def open_page(key):
    return Image.open(OLD/("review-"+key+".jpg")).convert("RGB")


def detect(photo,key,endpoints=None):
    rgb=np.asarray(photo,np.float32)
    blue=cv2.GaussianBlur(rgb[:,:,2]-rgb[:,:,0],(21,1),5)
    ends=np.array(ENDPOINTS[key] if endpoints is None else endpoints,dtype=float)
    knots=np.linspace(0,1,65)
    v=np.arange(N+1)/N
    rules=[];evidence=[]
    for f in v:
        xl,yl,xr,yr=ends[0]*(1-f)+ends[1]*f
        xs=xl+(xr-xl)*knots;pred=yl+(yr-yl)*knots
        peaks=[]
        for x,y in zip(xs,pred):
            x=int(np.clip(round(x),6,photo.width-7));y=round(y)
            levels=blue[y-25:y+26,x-4:x+5].mean(axis=1)
            p=int(np.argmax(levels))
            rng=np.arange(max(0,p-4),min(len(levels),p+5))
            weights=np.maximum(levels[rng]-.28*levels[p],0)
            peaks.append(y-25+np.average(rng,weights=weights) if weights.sum()>8 else np.nan)
        a=np.array(peaks);mid=np.isfinite(a);a=np.interp(knots,knots[mid],a[mid])
        a=np.median(sliding_window_view(np.pad(a,2,mode="edge"),5),axis=-1)
        # The extreme tips are faint; some page edges show blue print from the
        # sheet behind them. Only extrapolate locations unsupported by nearby knots.
        valid=(knots>.045)&(knots<.955)
        for _ in range(3):
            trend=np.polyval(np.polyfit(knots[valid],a[valid],3),knots)
            valid=(knots>.045)&(knots<.955)&(np.abs(a-trend)<4)
        a=np.where((np.abs(a-trend)>4)|(knots<.025)|(knots>.975),trend,a)
        a=cv2.GaussianBlur(a[None],(7,1),1.1)[0]
        rules.append(a)
        for x,y in zip((xs[1:-1]+xs[2:])/2,(a[1:-1]+a[2:])/2):
            x=round(x);iy=round(y);s=blue[iy-5:iy+6,x-2:x+3].mean(axis=1)
            if s.max()>32:
                w=np.maximum(s-.35*s.max(),0);evidence.append(abs(iy+np.average(np.arange(-5,6),weights=w)-y))
    rules=np.array(rules)
    assert np.min(np.diff(rules,axis=0))>48 and np.percentile(evidence,90)<2.2,(key,np.unravel_index(np.diff(rules,axis=0).argmin(),rules[:-1].shape),np.round(np.min(np.diff(rules,axis=0),axis=1)),np.percentile(evidence,90))
    geom=json.loads((STUDY/"scene.json").read_text(encoding="utf8"))["geometry"]
    geom.update(left=ends[:,0].tolist(),right=ends[:,2].tolist(),x=knots.tolist(),top=rules[0].tolist(),bot=rules[-1].tolist(),
                rules=rules.tolist(),uv_width=W,uv_height=N*PITCH,pitch=PITCH,first_base=PITCH,
                ruler_hold_p90_px=float(np.percentile(evidence,90)),ruler_checks=len(evidence))
    return geom


def normalize(photo,g):
    # Include a small margin below the last text rule for descenders.
    yy,xx=np.mgrid[:N*PITCH+1,:W+1].astype(np.float32);u=xx/W;v=yy/(N*PITCH)
    xl=np.interp(v[:,0],[0,1],g["left"])[:,None];xr=np.interp(v[:,0],[0,1],g["right"])[:,None]
    rules=np.array([np.interp(u[0],g["x"],q) for q in g["rules"]])
    idx=np.minimum(yy[:,0].astype(int)//PITCH,N-1);q=(yy[:,0]/PITCH-idx)[:,None]
    y=rules[idx]*(1-q)+rules[idx+1]*q
    return cv2.remap(np.array(photo),(xl+u*(xr-xl)).astype(np.float32),y.astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)


def handwriting(rgb):
    # Black strokes attenuate every channel. Blue ruling darkens the red
    # channel strongly, while leaving substantially more blue light.
    a=rgb.astype(np.float32)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(33,33))
    paper=cv2.GaussianBlur(cv2.morphologyEx(a,cv2.MORPH_CLOSE,kernel),(0,0),4)
    opacity=np.clip(1-a/np.maximum(paper,1),0,1)
    chroma=np.maximum(opacity[:,:,0]-opacity[:,:,2],0)
    dist=np.abs((np.arange(len(rgb))+PITCH//2)%PITCH-PITCH//2)
    neutral=np.clip(.5*(opacity[:,:,1]+opacity[:,:,2])-np.where(dist[:,None]<7,4.1,1.04)*chroma,0,1).astype(np.float32)
    # Within an actual ruling, estimate its residual from neighboring clear paper.
    padded=np.pad(neutral,((0,0),(29,29)),mode="edge")
    baseline=np.empty_like(neutral)
    for start in range(0,len(neutral),32):
        window=sliding_window_view(padded[start:start+32],59,axis=1)
        baseline[start:start+32]=np.partition(window,18,axis=2)[:,:,18]
    alpha=np.maximum(0,(neutral-baseline)/np.maximum(.3,1-baseline))
    return clean(alpha,.16)


def prepare():
    from operator_study import save_json
    results={}
    for key in ENDPOINTS:
        photo=open_page(key);g=detect(photo,key);flat=normalize(photo,g)
        alpha=handwriting(flat)
        save_json(LAB/(key+"-geometry.json"),g)
        np.savez_compressed(LAB/(key+"-ink.npz"),alpha=alpha)
        image_for(alpha,1.15).save(LAB/(key+"-lines.png"))
        rows=[]
        for nr in range(1,19):
            lower=nr*PITCH+10;upper=lower-PITCH
            y,x=np.where(alpha[upper:lower,8:-8]>.26)
            populated=len(x)>130
            rows.append(dict(line=nr,pixels=len(x),span=[int(x.min()+8),int(x.max()+8)] if populated else None))
        results[key]=dict(lines=rows,rule_p90=g["ruler_hold_p90_px"])
        print(key,"rule p90",round(g["ruler_hold_p90_px"],2),"written",sum(q["span"] is not None for q in rows),
              "ink",sum(q["pixels"] for q in rows))
    save_json(LAB/"ruled-lines.json",results)


if __name__=="__main__":
    cv2.setNumThreads(2)
    prepare()
