"""Rectify the sheet and isolate each handwritten token, keeping disconnected dots with their sign."""
from pathlib import Path
from shutil import copyfile
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw

from experiment import bound_mask, shape_mask
from ink_samples import FILES, OLD, ROOT, attenuation, clean
from operator_present import NEXT, TEXT, predict
from operator_study import scene, save_json
from round2_figures import font
from round2_freeze import dump_trace, sha
from round3_score import ink_box, load_trace

LAB=ROOT/"symbols"/"expressions-study"
PHOTO=OLD/"expressions-writing.jpg"
SOURCE = FILES / "expressions-writing.jpg"
SHA="50519fc165bfb966419872b2be92df28ff11bd67b539d6d06925a93af08c2657"
LINES=TEXT.splitlines()
SPEC=[
    ((351,538), [(315,312),(366,357),(408,397),(454,441),(500,490)],
     [[376,395,422,453,473,489,511], [373,395,416,448,473,489,511],
      [372,392,416,447,476,493,516], [372,396,413,449,473,498,517],
      [372,395,410,443,472,492,512]]),
    ((577,851), [(311,309),(347,341),(385,374),(431,415),(477,460)],
     [[599,620,641,663,681,705,726,755,779,801,829], [597,617,644,664,684,708,730,761,784,806,832],
      [598,618,646,666,681,712,729,764,788,813,832], [597,616,635,657,679,706,730,762,789,810,830],
      [597,616,631,649,671,693,713,742,771,794,816]])]


def existing_marks(canonical):
    oldphoto=Image.open(OLD/"operators-writing.jpg").convert("RGB")
    _,m=scene(oldphoto,"written")
    old=cv2.remap(np.asarray(oldphoto.convert("L")),m,None,cv2.INTER_CUBIC)
    new=np.asarray(canonical.convert("L"))
    sift=cv2.SIFT_create(contrastThreshold=.018)
    left=(slice(9,258),slice(2,192))
    a,x=sift.detectAndCompute(old[left],None); b,y=sift.detectAndCompute(new[left],None)
    def matches(p,q):
        return {m.queryIdx:m.trainIdx for m,n in cv2.BFMatcher().knnMatch(p,q,k=2) if m.distance<.68*n.distance}
    f=matches(x,y);r=matches(y,x)
    points=np.array([(a[i].pt,b[j].pt) for i,j in f.items() if r.get(j)==i])
    _,ids=np.unique(np.round(points[:,0],0),axis=0,return_index=True)
    oldxy,newxy=points[ids,0],points[ids,1]
    shifts=newxy-oldxy;median=np.median(shifts,axis=0)
    inside=np.linalg.norm(shifts-median,axis=1)<4
    assert inside.sum()>35
    # Relative lengths of long feature pairs check the scale independently of the new equations.
    delta=np.linalg.norm(oldxy[inside,None]-oldxy[inside][None,:],axis=2)
    delta2=np.linalg.norm(newxy[inside,None]-newxy[inside][None,:],axis=2)
    idx=np.triu(delta>70,1)
    return dict(matches=len(points),consistent=int(inside.sum()),
                median_shift_px=median.tolist(),median_scale_ratio=float(np.median(delta2[idx]/delta[idx])),
                p90_after_translation_px=float(np.percentile(np.linalg.norm(shifts[inside]-median,axis=1),90)))


def split_row(ink, mx, my, boundaries, row_id, label, centers):
    selected=(my>=boundaries[row_id]) & (my<boundaries[row_id+1])
    a=clean(np.where(selected,ink,0))
    n,labels,stats,_=cv2.connectedComponentsWithStats(np.uint8(a>.11),8)
    ids=np.zeros(n,np.int16)
    for j in range(1,n):
        if stats[j,cv2.CC_STAT_AREA]<3:continue
        region=labels==j
        col=int(np.argmin(np.abs(centers-np.median(mx[region]))))
        ids[j]=col+1
    core=ids[labels]
    _,near=cv2.distanceTransformWithLabels(np.uint8(core==0),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    nearest_owner=np.zeros(near.max()+1,np.int16)
    nearest_owner[near[core>0]]=core[core>0]
    owner=nearest_owner[near]
    near_core=cv2.dilate(np.uint8(core>0),np.ones((5,5),np.uint8))
    a*=near_core
    return a,owner


def extract():
    LAB.mkdir(exist_ok=True)
    if not PHOTO.exists():copyfile(SOURCE,PHOTO)
    assert sha(PHOTO)==SHA and sha(SOURCE)==SHA
    fixed=predict()
    photo=Image.open(PHOTO).convert("RGB")
    g,m=scene(photo,"expression sheet",((125,271,1194,289),(124,1592,1208,1558)))
    canonical=Image.fromarray(cv2.remap(np.array(photo),m,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE))
    canonical.save(LAB/"canonical.png")
    field=attenuation(canonical); mx,my=m[:,:,0],m[:,:,1]
    result=[]; inventory=[]
    qa=Image.new("RGB",(1170,825),"white"); dr=ImageDraw.Draw(qa)
    dr.text((25,12),"两道算式逐字提取",font=font(27),fill="#233f34")
    for k,((left,right),row_ends,cx) in enumerate(SPEC):
        local=(mx>=left)&(mx<right)&(my>289)&(my<524)
        ys,xs=np.where(local); x0,x1=xs.min(),xs.max()+1;y0,y1=ys.min(),ys.max()+1
        region=np.s_[y0:y1,x0:x1]
        xx,yy=mx[region],my[region]
        ink=np.where(local[region],field[region],0)
        frac=np.clip((xx-left)/(right-left),0,1)
        ys=[(1-frac)*p+frac*q for p,q in row_ends]
        mid=[np.full_like(frac,290)]+[(a+b)/2 for a,b in zip(ys,ys[1:])]+[np.full_like(frac,524)]
        union=np.zeros_like(ink)
        for j,centers in enumerate(cx):
            a,owner=split_row(ink,xx,yy,mid,j,LINES[k],np.array(centers))
            row=[]
            for pos,ch in enumerate(LINES[k]):
                part=a*(owner==pos+1); vy,vx=np.where(part>.018)
                assert len(vy)>0,(k,j,ch)
                l=max(0,vx.min()-1);r=min(part.shape[1],vx.max()+2)
                t=max(0,vy.min()-1);b=min(part.shape[0],vy.max()+2)
                mask=part[t:b,l:r];box=[int(x0+l),int(y0+t),int(x0+r),int(y0+b)]
                n,_,stats,_=cv2.connectedComponentsWithStats(shape_mask(mask),8)
                counts=stats[1:,cv2.CC_STAT_AREA].tolist()
                if ch=="=":assert len(counts)==2,(k,j,ch,counts)
                if ch=="÷":assert len(counts) in (2,3),(k,j,ch,counts)
                item=(ch,mask,box);row.append(item)
                ib=ink_box(item)
                assert 3<=ib[2]-ib[0]<=34 and 5<=ib[3]-ib[1]<=39,(k,j,ch,ib,counts)
                inventory.append(dict(equation=k+1,repetition=j+1,position=pos+1,token=ch,ink_box=ib,component_areas=counts))
                assert not np.any((union>.12)&(part>.12))
                np.maximum(union,part,out=union)
                left_px=72+pos*94; top_px=61+(k*5+j)*74
                thumb=Image.fromarray(np.uint8((1-mask)*255)).resize((2*mask.shape[1],2*mask.shape[0]),Image.Resampling.BICUBIC)
                qa.paste(thumb,(left_px+(83-thumb.width)//2,top_px+(55-thumb.height)//2))
                dr.text((left_px+36,top_px+52),ch,font=font(13),fill="#527666")
            dr.text((14,80+(k*5+j)*74),f"{k+1}.{j+1}",font=font(16),fill="#395548")
            assert len(row)==len(LINES[k]);result.append(row)
        # Check coverage on all the new handwriting, independently of the split at each row boundary.
        whole=clean(ink)
        missed=np.count_nonzero((whole>.20)&(union<.12))
        assert missed==0,(k,missed)
    qa.save(LAB/"segmentation.png")
    dump_trace(LAB/"observed.npz",[q for row in result for q in row])
    reg=existing_marks(canonical)
    save_json(LAB/"source.json",dict(photo_sha256=SHA,original_prediction=fixed["full"],marks=reg,
              ruling_p90_px=g["ruler_hold_p90_px"],cells=inventory))
    print("glyphs",len(inventory),"marks",reg)
    return result


def readings():
    raw=load_trace(LAB/"observed.npz"); offset=0; groups=[]
    for line in LINES:
        group=[]
        for j in range(5):
            row=raw[offset:offset+len(line)];offset+=len(line);group.append(row)
            assert "".join(t[0] for t in row)==line
        groups.append(group)
    assert offset==len(raw)
    return groups


if __name__=="__main__":extract()
