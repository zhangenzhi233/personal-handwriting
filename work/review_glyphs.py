"""Align the book review transcription to the ruled rows, then export audited specimens."""
from collections import defaultdict
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ink_samples import image_for
from operator_study import save_json
from paper_render import mask_data
from review_pages import LAB,PITCH
from round2_extract import curved_seam
from round2_figures import font
from experiment import bound_mask

PUNCT=set("。，、：；？！《》“”")
SPANS=[
 [(471,805),(243,892),(119,1056),(0,1067),(0,1053),(0,1056),(0,1056),(0,1067),(6,412),
  (127,1067),(0,1056),(0,1063),(0,1055),(0,1043),(0,1056),(0,517),(109,1065),(0,1053)],
 [(4,1067),(0,1067),(0,1066),(0,1067),(0,738),(80,1031),(0,1058),(0,1049),(0,1033),
  (0,1046),(0,1040),(0,953),(74,1026),(0,1042),(0,1028),(0,1034),(0,1019),(0,1022)],
 [(92,1067),(4,1058),(7,1026),(4,1029),(5,1035),(7,1050),(14,490)]]


def char_weight(c):
    if c in "。，、：；“”":return .44
    if c in "《》？":return .66
    if c=="―":return 1.85
    if c in "了小个上卜下十才不人八又":return .76
    if c in "一二三口子门方么为已己引从火车":return .86
    if c in "康激邀微哪额腾躲算醒偏撒":return 1.1
    return 1.


def align(alpha,text,left,right):
    """Minimum-cost sequence of character boundaries; use ink and punctuation shape."""
    n=len(text);w=alpha.shape[1];cols=np.arange(w+1)
    bits=alpha>.245
    # Ruling and descenders occupy the last ten pixels in this local coordinate system.
    strength=np.sum(np.maximum(alpha-.12,0)[:55],axis=0)
    boundary=np.r_[0,np.minimum(strength[1:],strength[:-1]),0]
    typical=np.array([char_weight(c) for c in text]);unit=(right-left)/typical.sum()
    start=np.full(w+1,np.inf);start[left]=0
    back=np.full((n,w+1),-1,np.int16)
    col_area=np.r_[0,np.cumsum(bits.sum(axis=0))]
    tall_area=np.r_[0,np.cumsum(bits[:35].sum(axis=0))]
    for k,c in enumerate(text):
        expectation=unit*typical[k];lo=max(5,int(expectation*.43));hi=int(expectation*1.79)+2
        following=np.full(w+1,np.inf)
        for width in range(lo,hi+1):
            counts=col_area[width:]-col_area[:-width];up=tall_area[width:]-tall_area[:-width]
            pen=((width-expectation)/max(4,expectation*.23))**2
            cost=start[:-width]+pen+np.maximum(0,6-counts)*1.7
            if c in "。，、：；":
                cost=cost+.22*up+.045*np.maximum(counts-55,0)
            elif c in "“”":
                cost=cost+.18*(counts-up)
            elif c not in "一二―□":
                cost=cost+.12*np.maximum(26-counts,0)+.09*np.maximum(12-up,0)
            dest=following[width:];better=cost<dest
            dest[better]=cost[better];back[k,width:][better]=cols[:-width][better]
        following+=1.35*boundary
        start=following
    assert np.isfinite(start[right]),text
    path=[right]
    for k in reversed(range(n)):path.append(int(back[k,path[-1]]))
    assert path[-1]==left
    return path[::-1]


def candidates():
    texts=(LAB/"review-lines.txt").read_text(encoding="utf8").strip().split("\n\n")
    cells=[]
    for p,part in enumerate(texts,1):
        alpha=np.load(LAB/f"page{p}-ink.npz")["alpha"]
        for n,(line,(left,right)) in enumerate(zip(part.splitlines(),SPANS[p-1],strict=True),1):
            y0=n*PITCH-52;a=alpha[y0:n*PITCH+11];xx=np.indices(a.shape)[1]
            cuts=align(a,line,left,right)
            borders=[np.full((len(a),1),left)]+[curved_seam(a.T,np.full(len(a),x),min(4,x-1,a.shape[1]-x-1))[:,None] for x in cuts[1:-1]]+[np.full((len(a),1),right)]
            for j,c in enumerate(line):
                owned=(xx>=borders[j])&(xx<borders[j+1])
                m=np.where(owned,a,0)
                ys,xs=np.where(m>.15)
                if not len(xs):continue
                xl=max(0,xs.min()-1);xr=min(a.shape[1],xs.max()+2);yt=max(0,ys.min()-1);yb=min(a.shape[0],ys.max()+2)
                ink=m[yt:yb,xl:xr]
                try: l,t,r,b=bound_mask(ink)
                except ValueError:continue
                touch=0
                for side in borders[j:j+2]:
                    x=np.clip(side[:,0],1,a.shape[1]-1)
                    touch+=int(np.sum((a[np.arange(len(a)),x-1]>.26)&(a[np.arange(len(a)),x]>.26)))
                h=b-t;w=r-l
                if c in PUNCT:
                    penalty=abs(w-12)*.035+abs(h-(22 if c in "《》？" else 10))*.04
                else:
                    penalty=abs(w/(max(h,1))-.78)*2.3+abs(h-36)*.042
                quality=touch*1.7+penalty+max(0,10-w)*.2
                quality+=int(c=="□" or w>65 or b+yt>=len(a) or w<3)*12
                if right>=1065 and j==len(line)-1:quality+=5
                cells.append(dict(id=f"{p}-{n:02}-{j+1:02}",page=p,line=n,index=j,c=c,png=mask_data(ink),
                                  box=[int(xl+l),int(y0+yt+t),int(xl+r),int(y0+yt+b)],offset=int(y0+yb-n*PITCH),
                                  cut=touch,q=round(quality,3)))
    save_json(LAB/"review-candidates.json",cells)
    return cells


def mask(cell):
    from base64 import b64decode
    from io import BytesIO
    return np.asarray(Image.open(BytesIO(b64decode(cell["png"]))).convert("L"),np.float32)/255


def contact(cells,name,ncols=14):
    w,h=57,70
    for page,start in enumerate(range(0,len(cells),ncols*9),1):
        part=cells[start:start+ncols*9]
        sheet=Image.new("RGB",(ncols*w,((len(part)+ncols-1)//ncols)*h),"#f6f8f7")
        d=ImageDraw.Draw(sheet)
        for i,cell in enumerate(part):
            x=i%ncols*w;y=i//ncols*h
            im=image_for(mask(cell),1.08)
            im.thumbnail((51,42));sheet.paste(im,(x+(w-im.width)//2,y+(44-im.height)//2))
            d.text((x+2,y+42),cell["c"],font=font(15),fill="#17342b")
            d.text((x+20,y+47),str(start+i+1),font=font(10),fill="#425a50")
        sheet.save(LAB/f"{name}-{page}.png")


def select(cells):
    groups=defaultdict(list)
    for q in cells:
        if q["q"]<9 and q["c"] not in "□―":groups[q["c"]].append(q)
    ranks=[sorted((sorted(v,key=lambda q:q["q"])[rank] for v in groups.values() if len(v)>rank),key=lambda x:x["id"]) for rank in range(3)]
    save_json(LAB/"review-choices.json",[[v["id"] for v in x] for x in ranks])
    for i,r in enumerate(ranks):
        contact(r,"choice"+str(i))
    print("cells",len(cells),"ranks",[len(v) for v in ranks])


if __name__=="__main__":select(candidates())
