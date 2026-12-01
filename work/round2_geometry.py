from pathlib import Path
import json
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from ink_samples import ROOT, OLD, STUDY, gray, attenuation, FONT
from paper_render import ruling

LAB=ROOT/"round2"
FROZEN=ROOT/"round2-blind"
A="电机转了两圈，小车停在白线前"
B="白线旁的路灯亮了"
W,H=1066,1285
def inside(xy,rect):
    x,y=xy.T;l,t,r,b=rect
    return (x>l)&(x<r)&(y>t)&(y<b)

def register(older,new):
    prior=np.asarray(older.convert("L"))
    current=np.asarray(new.convert("L"))
    oldmask=np.zeros_like(prior);newmask=np.zeros_like(current)
    for mask,regions in [(oldmask,[(35,77,510,225),(24,279,958,562),(20,563,360,735),(21,1564,1125,1615)]),
                         (newmask,[(92,48,565,204),(47,205,1060,556),(26,526,417,725),(19,1593,1186,1649)])]:
        for l,t,r,b in regions:mask[t:b,l:r]=255
    sift=cv2.SIFT_create(nfeatures=7000,contrastThreshold=.018)
    k1,d1=sift.detectAndCompute(prior,oldmask);k2,d2=sift.detectAndCompute(current,newmask)
    matcher=cv2.BFMatcher()
    def pairs(a,b):
        return {m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(a,b,k=2) if m.distance<.71*n.distance}
    f=pairs(d1,d2);rev=pairs(d2,d1)
    pairs1=[(k1[i].pt,k2[j].pt) for i,j in f.items() if rev.get(j)==i]
    pairs1=np.asarray(pairs1,dtype=np.float64)
    # Repeated SIFT orientations at the same feature count as one correspondence.
    _,idx=np.unique(np.round(pairs1[:,0],0),axis=0,return_index=True);pairs1=pairs1[np.sort(idx)]
    oldxy,newxy=pairs1[:,0],pairs1[:,1]
    hold=inside(oldxy,(481,394,962,447))|inside(oldxy,(9,604,367,735))
    hold|=(np.floor(oldxy[:,0]/78).astype(int)+np.floor(oldxy[:,1]/73).astype(int))%6==2
    cv2.setRNGSeed(2743)
    transform,ins=cv2.findHomography(oldxy[~hold],newxy[~hold],cv2.RANSAC,3.8,maxIters=18000,confidence=.999)
    assert transform is not None and ins.sum()>20
    px=cv2.perspectiveTransform(oldxy[None].astype(np.float32),transform)[0]
    residual=np.linalg.norm(px-newxy,axis=1)
    diagnostics={"fit_inliers":int(ins.sum()),"fit_candidates":int((~hold).sum()),"held_matches":int(hold.sum()),
                 "hold_median_px":float(np.median(residual[hold])),"hold_p90_px":float(np.percentile(residual[hold],90))}
    return transform,diagnostics

def estimate_rule(img,ends):
    photo=gray(img);l,y0,r,y1=ends;xs=np.linspace(l,r,65);ys=[]
    sm=cv2.GaussianBlur(photo,(7,1),1.8);contrast=cv2.GaussianBlur(sm,(1,0),3.9)-sm
    for x,p in zip(xs,np.linspace(y0,y1,len(xs))):
        x=int(round(x));p=int(round(p))
        col=contrast[p-13:p+14,x-3:x+4].mean(axis=1)
        peak=col.argmax();inds=np.arange(max(0,peak-2),min(len(col),peak+3));wgt=np.maximum(.001,col[inds]-.20*col[peak])
        ys.append(p-13+np.average(inds,weights=wgt))
    ys=np.asarray(ys);ys[[0,-1]]=[2*ys[1]-ys[2],2*ys[-2]-ys[-3]]
    return xs, np.convolve(np.pad(ys,1,mode="edge"),[.18,.64,.18],mode="valid")

def paper_map(older):
    xt,yt=estimate_rule(older,(55,262,1119,273))
    xb,yb=estimate_rule(older,(27,1552,1118,1566))
    u,v=np.meshgrid(np.linspace(0,1,W+1),np.linspace(0,1,H+1))
    top=np.interp(u,np.linspace(0,1,len(yt)),yt);bottom=np.interp(u,np.linspace(0,1,len(yb)),yb)
    x=(xt[0]*(1-u)+xt[-1]*u)*(1-v)+(xb[0]*(1-u)+xb[-1]*u)*v
    y=(1-v)*top+v*bottom
    return np.dstack([x,y]).astype(np.float32)

def photo_grid(canon):
    crop=canon.crop((340,265,1000,930))
    w,h=crop.size
    sheet=Image.new("RGB",(w+55,h+40),"#fff");sheet.paste(crop,(43,30))
    d=ImageDraw.Draw(sheet);f=ImageFont.truetype("arial.ttf",12)
    for x in range(350,1000,25):
        xx=x-340+43;d.text((xx-8,8),str(x) if x%50==0 else "",font=f,fill="#70412e");d.line((xx,23,xx,30),fill="#ad6341")
    for y in range(275,930,25):
        yy=y-265+30;d.text((2,yy-7),str(y),font=f,fill="#70412e");d.line((35,yy,43,yy),fill="#ad6341")
    sheet.save(LAB/"coordinate-grid.png")

def main():
    LAB.mkdir(exist_ok=True)
    prev=Image.open(OLD/"calibration-chinese.jpg").convert("RGB")
    pic=Image.open(OLD/"round2-writing.jpg").convert("RGB")
    mat,info=register(prev,pic)
    m=paper_map(prev)
    maps=cv2.perspectiveTransform(m.reshape(1,-1,2),mat).reshape(m.shape)
    canon=cv2.remap(np.asarray(pic),maps[:,:,0],maps[:,:,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    cc=Image.fromarray(canon);cc.save(LAB/"canonical.png")
    photo_grid(cc)
    both=cv2.warpPerspective(np.asarray(pic),np.linalg.inv(mat),prev.size,flags=cv2.INTER_CUBIC)
    Image.fromarray(both).save(LAB/"new-in-old-camera.jpg",quality=96)
    for k,im,ends in [("prior_header",prev,(55,262,1119,273)),("new_header",pic,(100,182,1196,279))]:
        x,y=estimate_rule(im,ends)
        slope=np.polyfit(x,y,1)[0];info[k+"_degrees"]=float(np.degrees(np.arctan(slope)))
    info["prior_to_new"]=mat.tolist()
    (LAB/"geometry.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    print(info)
if __name__=="__main__":main()

