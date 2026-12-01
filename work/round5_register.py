"""Align the new fifth-round photograph using marks that were already on the sheet."""
import json
from pathlib import Path
from shutil import copyfile
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ink_samples import FILES, OLD,ROOT
from round2_freeze import sha
from round2_geometry import paper_map
from round3_register import features,PAD
from round5_prediction import LAB as FROZEN, DELIVERY, TEXT

LAB=ROOT/"round5"
ORIGINAL=OLD/"round5-writing.jpg"
SOURCE = FILES / "round5-writing.jpg"


def seal_check():
    spec=json.loads((FROZEN/"predictions.json").read_text(encoding="utf8"))
    inputs=json.loads((FROZEN/"input-hashes.json").read_text(encoding="utf8"))
    assert inputs["manifest_sha256"]==sha(FROZEN/"predictions.json") and spec["text"]==TEXT
    for key,digest in (inputs["files"]|spec.get("input_sha256",{})).items():
        old=LAB/"v4-source"/Path(key).name
        assert sha(ROOT/key)==digest or old.is_file() and sha(old)==digest,key
    for block in spec["controls"].values():
        assert sha(FROZEN/block["file"])==block["sha256"] and sha(FROZEN/block["trace"])==block["trace_sha256"]
    assert sha(DELIVERY)==spec["controls"]["current"]["sha256"]
    return spec


def register(prev,cur):
    # The new handwriting is below the right-hand group in the current image.
    old_marks=[(45,72,520,220),(32,233,385,733),(24,738,519,1322),(523,261,995,554),(533,591,988,1150),(31,1540,1180,1645)]
    new_marks=[(134,142,590,270),(119,280,465,767),(107,773,582,1319),(582,290,1060,595),(586,624,1043,1149),(126,1554,1234,1639)]
    f,d=features(prev,old_marks);g,e=features(cur,new_marks)
    def mutual(a,b):
        return {m.queryIdx:m.trainIdx for m,n in cv2.BFMatcher().knnMatch(a,b,k=2) if m.distance<.68*n.distance}
    forward=mutual(d,e);back=mutual(e,d)
    xy=np.asarray([(f[i].pt,g[j].pt) for i,j in forward.items() if back.get(j)==i])
    _,unique=np.unique(np.round(xy[:,0]),axis=0,return_index=True);xy=xy[np.sort(unique)]
    a,b=xy[:,0].astype(np.float32),xy[:,1].astype(np.float32);x,y=a.T
    near=((x>543)&(y>1075)&(y<1152))|((x>356)&(y>1149)&(y<1320))|((x>843)&(y>1538))
    hold=near|((np.floor(x/82)+np.floor(y/67))%6==3)
    cv2.setRNGSeed(519);mat,ins=cv2.findHomography(a[~hold],b[~hold],cv2.RANSAC,3.0,confidence=.999,maxIters=16000)
    assert mat is not None and ins.sum()>300
    delta=np.linalg.norm(cv2.perspectiveTransform(a[None],mat)[0]-b,axis=1)
    def summary(k):
        return {"n":int(k.sum()),"median_px":float(np.median(delta[k])),"p90_px":float(np.percentile(delta[k],90))}
    return mat,{"inliers":int(ins.sum()),"held":summary(hold),"nearby":summary(near)}


def main():
    cv2.setNumThreads(2);LAB.mkdir(exist_ok=True);seal_check()
    if not ORIGINAL.is_file():copyfile(SOURCE,ORIGINAL)
    assert sha(ORIGINAL)==sha(SOURCE)
    source=Image.open(ORIGINAL).convert("RGB")
    previous=Image.open(OLD/"round4-writing.jpg").convert("RGB")
    mat,errors=register(previous,source)
    base=paper_map(Image.open(OLD/"calibration-chinese.jpg").convert("RGB"))
    tangent=(base[:,6,:]-base[:,0,:])/6
    pad=base[:,:1,:]+np.arange(-PAD,0,dtype=np.float32)[None,:,None]*tangent[:,None,:]
    base=np.concatenate((pad,base),axis=1)
    def transform(folder,file,key):
        return np.asarray(json.loads((ROOT/folder/file).read_text(encoding="utf8"))[key])
    joint=mat@transform("round4","registration.json","round3_to_round4")@transform("round3","registration.json","round2_to_current")@transform("round2","geometry.json","prior_to_new")
    coords=cv2.perspectiveTransform(base.reshape(1,-1,2),joint).reshape(base.shape)
    canon=Image.fromarray(cv2.remap(np.asarray(source),coords[:,:,0],coords[:,:,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE))
    canon.save(LAB/"canonical.png")
    l,t,r,b=500,796,1010,1105
    patch=canon.crop((l,t,r,b))
    board=Image.new("RGB",(patch.width+55,patch.height+50),"#f6f5ee");board.paste(patch,(45,29))
    draw=ImageDraw.Draw(board)
    for x in range(l,r,10):
        px=45+x-l;draw.line((px,23,px,28),fill="#9b775a")
        if x%20==0:draw.text((px-8,6),str(x),fill="#294334")
    for y in range(800,b,10):
        py=29+y-t;draw.line((39,py,44,py),fill="#477e68")
        if y%20==0:draw.text((8,py-5),str(y),fill="#294334")
    board.save(LAB/"grid.png")
    errors.update({"source_sha256":sha(ORIGINAL),"round4_to_round5":mat.tolist(),"manifest_sha256":sha(FROZEN/"predictions.json")})
    (LAB/"registration.json").write_text(json.dumps(errors,indent=2),encoding="utf8")
    print("source",sha(ORIGINAL),"held and near",errors["held"],errors["nearby"],canon.size)


if __name__=="__main__":main()
