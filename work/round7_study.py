"""Compare the sealed bridge sentence to five new specimens on the same sheet."""
import json
from itertools import combinations

import cv2
import numpy as np
from PIL import Image, ImageDraw

from division_measure import OLD_RULES
from experiment import outline_pair
from ink_samples import ROOT, OLD, attenuation, clean, image_for
from operator_study import scene, save_json
from round2_extract import curved_seam
from round2_figures import font
from round2_freeze import sha, dump_trace
from round3_register import features
from round3_score import ink_box, load_trace
from round6_measure import on_paper
from round6_result import NEXT as TEXT, NEXT_DIR as SEAL, NEXT_PREVIEW

LAB=ROOT/"round7"
PHOTO=OLD/"round7-writing.jpg"
COMMA=TEXT.index("，")
# Landmarks are expressed in the 2x inspection crop at native origin (551,910).
RECT=(551,910,953,1158)
GUIDE_X=[0,105,190,275,360,445,535,620,715,802]
ROW_EDGES=[
 [21,21,18,17,15,13,13,13,13,13],
 [125,122,119,119,116,113,112,111,115,115],
 [215,213,210,202,198,196,200,195,192,192],
 [309,300,292,283,278,275,278,274,266,266],
 [394,391,379,374,370,361,361,351,342,342],
 [485,484,482,476,470,460,455,447,437,437]]
COL_EDGES=[
 [89,139,192,253,329,354,441,503,556,620,680],
 [93,139,194,264,342,368,447,510,564,635,685],
 [91,139,191,274,352,375,454,511,564,628,688],
 [98,151,203,280,355,383,463,525,580,641,694],
 [92,150,213,293,369,389,475,535,587,642,699]]
# These two boundaries cut through touching ink in the source photograph.
UNCLEAR={2:{6,7},3:{1,2}}


def seal():
    m=json.loads((SEAL/"prediction.json").read_text(encoding="utf8"))
    assert m["text"]==TEXT and m["inferred_chars"]==["座"]
    for k,p in (("page",SEAL/"prediction.png"),("trace",SEAL/"glyphs.npz"),("inferred",SEAL/"inferred.json"),("preview",NEXT_PREVIEW)):
        assert sha(p)==m["hashes"][k],p
    for k,v in m["inputs"].items():
        assert any(p.is_file() and sha(p)==v for p in (SEAL/"source"/k,ROOT/k)),k
    row=load_trace(SEAL/"glyphs.npz")
    assert "".join(q[0] for q in row)==TEXT
    on_paper(row,SEAL/"prediction.png")
    return m,row


def registration(photo):
    previous=Image.open(OLD/"round6-chinese-writing.jpg").convert("RGB").transpose(Image.Transpose.ROTATE_90)
    old=np.asarray(json.loads((ROOT/"round6/source.json").read_text(encoding="utf8"))["transform"])
    a,da=features(previous,[(47,95,1135,960),(44,962,451,1191),(43,1545,1132,1635)])
    b,db=features(photo,[(46,41,1170,957),(57,954,505,1206),(53,1550,1180,1664)])
    def neighbors(x,y):
        return {f.queryIdx:f.trainIdx for f,g in cv2.BFMatcher().knnMatch(x,y,k=2) if f.distance<.64*g.distance}
    ab,ba=neighbors(da,db),neighbors(db,da)
    matches=np.array([(a[i].pt,b[j].pt) for i,j in ab.items() if ba.get(j)==i],np.float32)
    _,ind=np.unique(np.round(matches[:,0]),axis=0,return_index=True)
    p,q=matches[ind,0],matches[ind,1]
    near=(p[:,1]>962)&(p[:,1]<1190)&(p[:,0]<450)
    held=(p[:,0]//64+p[:,1]//57)%4==1
    cv2.setRNGSeed(708)
    # At this angle the lower half of the paper bends relative to the header.
    # Estimate its local plane from the neighboring old prose and probability lines.
    local=(p[:,1]>710)&(p[:,1]<1192)&(p[:,0]<839)
    h,good=cv2.findHomography(p[local&~held],q[local&~held],cv2.RANSAC,2.1,maxIters=12000)
    delta=np.linalg.norm(cv2.perspectiveTransform(p[None],h)[0]-q,axis=1)
    near=near&held
    # A spatially held-out subset of the old adjacent lines tests the local plane.
    assert near.sum()>45 and good.sum()>150 and np.percentile(delta[near],90)<4,(near.sum(),good.sum(),np.percentile(delta[near],[10,50,85,90,95]),h.tolist())
    pose=h@old
    _,base=scene(Image.open(OLD/"expressions-writing.jpg").convert("RGB"),"reference",OLD_RULES)
    mapping=cv2.perspectiveTransform(base.reshape(1,-1,2),pose).reshape(base.shape)
    return mapping,dict(fit=int(good.sum()),held=int(near.sum()),local_p90=float(np.percentile(delta[near],90)),transform=pose.tolist())


def extract():
    photo=Image.open(PHOTO).convert("RGB")
    mapping,proof=registration(photo)
    l,t,r,b=RECT
    raw=np.array(attenuation(photo.crop(RECT)))
    yy,xx=np.indices(raw.shape)
    rows=[curved_seam(raw,np.interp(2*xx[0],GUIDE_X,v)/2,4) for v in ROW_EDGES]
    labels=np.zeros(raw.shape,np.uint8);conflicts=[]
    for i,vertical in enumerate(COL_EDGES):
        band=(yy>=rows[i])&(yy<rows[i+1])
        cuts=[]
        for j,edge in enumerate(vertical):
            window=raw*band
            cut=curved_seam(window.T,np.full(raw.shape[0],edge/2),5)
            cross=(window[np.arange(len(cut)),cut]>.30)&(window[np.arange(len(cut)),cut-1]>.30)
            if cross.any(): conflicts.append([i+1,j+1,int(cross.sum())])
            cuts.append(cut[:,None])
        idx=sum((xx>=cut).astype(np.uint8) for cut in cuts)
        labels[band]=i*len(TEXT)+idx[band]+1
    mx,my=mapping.transpose(2,0,1);area=(mx>=l)&(mx<r)&(my>=t)&(my<b)
    ys,xs=np.where(area);x0,x1=xs.min(),xs.max()+1;y0,y1=ys.min(),ys.max()+1
    local=mapping[y0:y1,x0:x1]-[l,t]
    owners=cv2.remap(labels,local.astype(np.float32),None,cv2.INTER_NEAREST)
    ink=clean(cv2.remap(raw,local.astype(np.float32),None,cv2.INTER_CUBIC).clip(0,1))
    board=Image.new("RGB",(len(TEXT)*66+40,5*71+42),"white");d=ImageDraw.Draw(board)
    for j,c in enumerate(TEXT):d.text((46+j*66,19),c,font=font(17),anchor="mm",fill="#234c43")
    result=[]
    for i in range(5):
        row=[]
        for j,c in enumerate(TEXT):
            a=np.where(owners==i*len(TEXT)+j+1,ink,0)
            y,x=np.where(a>.025);lt=max(x.min()-1,0);rt=min(x.max()+2,a.shape[1]);tp=max(y.min()-1,0);bt=min(y.max()+2,a.shape[0])
            cell=(c,a[tp:bt,lt:rt],[int(x0+lt),int(y0+tp),int(x0+rt),int(y0+bt)])
            box=ink_box(cell)
            assert 2<=box[2]-box[0]<=55 and 4<=box[3]-box[1]<=60,(i,j,box)
            pic=image_for(cell[1],1.1);pic=pic.resize((round(pic.width*1.2),round(pic.height*1.2)),Image.Resampling.LANCZOS)
            board.paste(pic,(46+j*66-pic.width//2,71+i*71-pic.height//2));row.append(cell)
        result.append(row)
    board.save(LAB/"segments.png")
    dump_trace(LAB/"observed.npz",[v for row in result for v in row])
    save_json(LAB/"source.json",{**proof,"photo":sha(PHOTO),"boundary_crossings":conflicts,"units":"paper pixels"})
    print("registration",proof["held"],proof["local_p90"],"crossings",conflicts)
    return result


def rows():
    data=load_trace(LAB/"observed.npz")
    assert len(data)==5*len(TEXT)
    return [data[i:i+len(TEXT)] for i in range(0,len(data),len(TEXT))]


def layout(row):
    b=np.array([ink_box(z) for z in row])
    bases=[np.median(b[:COMMA,3]),np.median(b[COMMA+1:,3])]
    return dict(width=int(b[:,2].max()-b[:,0].min()),widths=(b[:,2]-b[:,0]).tolist(),bases=bases,
                lift=float(bases[0]-bases[1]),gaps=(b[1:,0]-b[:-1,2]).tolist(),
                centers=np.diff((b[:,0]+b[:,2])/2).tolist(),boxes=b.tolist())


def score(pred,reals,first_index=0,ignore=()):
    p=layout(pred);positions={j:[] for j in range(len(TEXT)) if TEXT[j]!="，"}
    centers=[];gaps=[]
    for nr,row in enumerate(reals,first_index):
        m=layout(row)
        skip=UNCLEAR.get(nr,set())|set(ignore)
        for j in positions:
            if j not in skip:positions[j].append(outline_pair(pred[j][1],row[j][1]))
        for j in range(len(TEXT)-1):
            if j not in skip and j+1 not in skip:
                centers.append(abs(p["centers"][j]-m["centers"][j]))
                gaps.append(abs(p["gaps"][j]-m["gaps"][j]))
    return dict(position={str(k):float(np.mean(v)) if v else None for k,v in positions.items()},
                center=float(np.mean(centers)),edge=float(np.mean(gaps)),intervals=len(centers),layout=p)


def blind():
    m,before=seal();real=extract()
    human=[score(a,[b],j,UNCLEAR.get(i,())) for (i,a),(j,b) in combinations(list(enumerate(real))[2:],2)]
    record=dict(seal=m["hashes"],photo=sha(PHOTO),trace=sha(LAB/"observed.npz"),
                all=score(before,real),held=score(before,real[2:],2),real=[layout(row) for row in real],
                human={str(i):float(np.mean([q["position"][str(i)] for q in human if q["position"][str(i)] is not None])) for i,c in enumerate(TEXT) if c!="，"})
    save_json(LAB/"blind.json",record)
    print("real",[(r["width"],r["lift"],r["widths"][3]) for r in record["real"]],"before",record["held"]["center"],record["held"]["layout"]["lift"],record["held"]["layout"]["widths"][3])


if __name__=="__main__":
    cv2.setNumThreads(2)
    blind()
