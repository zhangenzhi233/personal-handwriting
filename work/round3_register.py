"""Register the latest sheet using existing marks only. Keep the left paper margin."""
from pathlib import Path
from shutil import copyfile
import json
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from ink_samples import FILES, ROOT,OLD
from round2_geometry import paper_map
from round2_freeze import sha
from round3_prediction import DIRECTORY as BLIND, DELIVERY

LAB=ROOT/"round3"
SOURCE = FILES / "round3-writing.jpg"
COPY=OLD/"round3-writing.jpg"
PAD=90

def features(im,rects):
    src=np.asarray(im.convert('L'));mask=np.zeros(src.shape,np.uint8)
    for l,t,r,b in rects:mask[t:b,l:r]=255
    return cv2.SIFT_create(nfeatures=9000,contrastThreshold=.016).detectAndCompute(src,mask)

def register(prev,current):
    f,d=features(prev,[(86,43,571,205),(46,204,427,710),(566,242,1054,550),(551,590,1044,1154),(13,1591,1181,1646)])
    g,e=features(current,[(90,95,562,224),(79,247,425,745),(570,266,1052,554),(578,600,1043,1159),(87,1564,1232,1655)])
    def nearest(a,b):
        return {u.queryIdx:u.trainIdx for u,v in cv2.BFMatcher().knnMatch(a,b,k=2) if u.distance<.69*v.distance}
    goes=nearest(d,e);back=nearest(e,d)
    pairs=np.asarray([(f[i].pt,g[j].pt) for i,j in goes.items() if back.get(j)==i])
    _,idx=np.unique(np.round(pairs[:,0]),axis=0,return_index=True);pairs=pairs[np.sort(idx)]
    a=pairs[:,0].astype(np.float32);b=pairs[:,1].astype(np.float32);x,y=a.T
    hold=(np.floor(x/85)+np.floor(y/64))%5==3
    near=((y>604)&(y<700)&(x<428))|((y>755)&(y<1050)&(x>540)&(x<742))
    hold|=near
    cv2.setRNGSeed(30331)
    mat,ins=cv2.findHomography(a[~hold],b[~hold],cv2.RANSAC,3.5,confidence=.999,maxIters=14000)
    assert mat is not None and int(ins.sum())>120
    projected=cv2.perspectiveTransform(a[None],mat)[0]
    delta=np.linalg.norm(projected-b,axis=1)
    def info(m):
        return {'count':int(m.sum()),'median':float(np.median(delta[m])),'p90':float(np.percentile(delta[m],90))}
    return mat,{'fit_inliers':int(ins.sum()),'fit_candidates':int((~hold).sum()),'held':info(hold),'local_check':info(near)}

def main():
    cv2.setNumThreads(2);LAB.mkdir(exist_ok=True)
    signature=json.loads((BLIND/'prediction.json').read_text(encoding='utf8'))
    assert sha(BLIND/'prediction.png')==sha(DELIVERY)==signature['image_sha256']
    assert sha(BLIND/'glyphs.npz')==signature['trace_sha256']
    for p,h in signature['input_sha256'].items():
        archived=LAB/'v2-source'/Path(p).name
        source=ROOT/p
        assert sha(source)==h or (archived.exists() and sha(archived)==h),p
    if not COPY.exists():copyfile(SOURCE,COPY)
    assert sha(COPY)==sha(SOURCE)
    prev=Image.open(OLD/'round2-writing.jpg').convert('RGB')
    curr=Image.open(COPY).convert('RGB')
    mat,stats=register(prev,curr)
    pre=np.asarray(json.loads((ROOT/'round2'/'geometry.json').read_text(encoding='utf8'))['prior_to_new'])
    paper=paper_map(Image.open(OLD/'calibration-chinese.jpg').convert('RGB'))
    left_tangent=(paper[:,6,:]-paper[:,0,:])/6
    extra=paper[:,0:1,:]+np.arange(-PAD,0,dtype=np.float32)[None,:,None]*left_tangent[:,None,:]
    m=np.concatenate((extra,paper),axis=1)
    m=cv2.perspectiveTransform(m.reshape(1,-1,2),mat@pre).reshape(m.shape)
    img=Image.fromarray(cv2.remap(np.asarray(curr),m[:,:,0],m[:,:,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE))
    img.save(LAB/'canonical.png')
    grid=img.crop((45,446,560,770));w,h=grid.size
    board=Image.new('RGB',(w+50,h+37),'#faf9f6');board.paste(grid,(39,25));draw=ImageDraw.Draw(board)
    font=ImageFont.truetype("arial.ttf",12)
    for X in range(50,561,10):
        xx=X-45+39;draw.line((xx,20,xx,24),fill='#a44737')
        if X%50==0:draw.text((xx-7,2),str(X),font=font,fill='#374f44')
    for Y in range(450,771,10):
        yy=Y-446+25;draw.line((34,yy,38,yy),fill='#a44737')
        if Y%20==0:draw.text((5,yy-7),str(Y),font=font,fill='#374f44')
    board.save(LAB/'grid.png')
    stats.update({'source_sha256':sha(COPY),'pre_png_sha256':sha(DELIVERY),'round2_to_current':mat.tolist(),'paper_left_extension':PAD})
    (LAB/'registration.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf8')
    print('registration',stats)
if __name__=='__main__':main()
