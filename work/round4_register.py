"""Retain the source photo and align its old writing with the preceding view."""
from pathlib import Path
from shutil import copyfile
import json
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ink_samples import FILES, ROOT, OLD
from round2_geometry import paper_map
from round2_freeze import sha
from round3_register import features, PAD
from round4_prediction import LAB as FROZEN, DELIVERY, TEXT

LAB = ROOT / 'round4'
SOURCE = FILES / "round4-writing.jpg"
ORIGINAL = OLD / 'round4-writing.jpg'

def seal_check():
    spec = json.loads((FROZEN/'predictions.json').read_text(encoding='utf8'))
    assert spec['text']==TEXT
    for block in spec['controls'].values():
        assert sha(FROZEN/block['file'])==block['sha256']
        assert sha(FROZEN/block['trace'])==block['trace_sha256']
    assert sha(DELIVERY)==spec['controls']['current']['sha256']
    for rel,signature in spec['input_sha256'].items():
        path=ROOT/rel; old=LAB/'v3-source'/Path(rel).name
        assert sha(path)==signature or (old.exists() and sha(old)==signature),rel
    return spec

def register(prev,cur):
    first=[(90,85,566,225),(72,246,426,744),(572,261,1050,560),(579,602,1042,1159),(73,747,556,1026),(85,1556,1234,1656)]
    second=[(49,70,526,216),(36,232,382,728),(525,254,998,550),(535,590,994,1154),(23,738,520,1024),(42,1519,1179,1645)]
    f,d=features(prev,first);g,e=features(cur,second)
    def mutual(a,b):
        return {m.queryIdx:m.trainIdx for m,n in cv2.BFMatcher().knnMatch(a,b,k=2) if m.distance<.69*n.distance}
    forward=mutual(d,e);back=mutual(e,d)
    xy=np.asarray([(f[i].pt,g[j].pt) for i,j in forward.items() if back.get(j)==i])
    _,indices=np.unique(np.round(xy[:,0]),axis=0,return_index=True);xy=xy[np.sort(indices)]
    a,b=xy[:,0].astype(np.float32),xy[:,1].astype(np.float32);x,y=a.T
    near=((x<550)&(y>952)&(y<1027))|((x<848)&(x>575)&(y>1041)&(y<1148))|((x<370)&(y>1585))
    hold=near|((np.floor(x/78)+np.floor(y/67))%5==2)
    cv2.setRNGSeed(411)
    mat,ins=cv2.findHomography(a[~hold],b[~hold],cv2.RANSAC,3.5,confidence=.999,maxIters=16000)
    assert mat is not None and int(ins.sum())>150
    diff=np.linalg.norm(cv2.perspectiveTransform(a[None],mat)[0]-b,axis=1)
    def stats(mask):
        return {'n':int(mask.sum()),'median_px':float(np.median(diff[mask])),'p90_px':float(np.percentile(diff[mask],90))}
    return mat,{'fit_inliers':int(ins.sum()),'held':stats(hold),'nearby':stats(near)}

def main():
    cv2.setNumThreads(2);LAB.mkdir(exist_ok=True);spec=seal_check()
    if not ORIGINAL.exists():copyfile(SOURCE,ORIGINAL)
    assert sha(ORIGINAL)==sha(SOURCE)
    cur=Image.open(ORIGINAL).convert('RGB');prev=Image.open(OLD/'round3-writing.jpg').convert('RGB')
    mat,quality=register(prev,cur)
    base=paper_map(Image.open(OLD/'calibration-chinese.jpg').convert('RGB'))
    tangent=(base[:,6,:]-base[:,0,:])/6
    extra=base[:,:1,:]+np.arange(-PAD,0,dtype=np.float32)[None,:,None]*tangent[:,None,:]
    base=np.concatenate((extra,base),axis=1)
    r2=np.asarray(json.loads((ROOT/'round2'/'geometry.json').read_text(encoding='utf8'))['prior_to_new'])
    r3=np.asarray(json.loads((ROOT/'round3'/'registration.json').read_text(encoding='utf8'))['round2_to_current'])
    m=cv2.perspectiveTransform(base.reshape(1,-1,2),mat@r3@r2).reshape(base.shape)
    canon=Image.fromarray(cv2.remap(np.asarray(cur),m[:,:,0],m[:,:,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE))
    canon.save(LAB/'canonical.png')
    l,t,r,b=40,738,525,1050;patch=canon.crop((l,t,r,b))
    view=Image.new('RGB',(patch.width+50,patch.height+43),'#f7f7f2');view.paste(patch,(42,28))
    d=ImageDraw.Draw(view);f=ImageFont.truetype("arial.ttf",12)
    for X in range(l,r,10):
        xx=42+X-l;d.line((xx,22,xx,27),fill='#9e5540')
        if X%50==0:d.text((xx-8,3),str(X),font=f,fill='#3a4b42')
    for Y in range(740,b,10):
        yy=28+Y-t;d.line((36,yy,41,yy),fill='#9e5540')
        if Y%20==0:d.text((4,yy-7),str(Y),font=f,fill='#3a4b42')
    view.save(LAB/'grid.png')
    quality.update({'source_sha256':sha(ORIGINAL),'round3_to_round4':mat.tolist(),'manifest_sha256':sha(FROZEN/'predictions.json')})
    (LAB/'registration.json').write_text(json.dumps(quality,indent=2),encoding='utf8')
    print('source',quality['source_sha256'],'matched',quality['held'],quality['nearby'],'frozen', list(spec['controls']))

if __name__=='__main__':main()
