from pathlib import Path
import json
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

project = os.environ.get("PERSONAL_INK_PROJECT")
ROOT = Path(project).expanduser().resolve() / "work" if project else Path(__file__).resolve().parent
OLD = ROOT / "originals"
FILES = Path(os.environ.get("PERSONAL_INK_ACQUISITION", OLD))
BLANK = OLD / "calibration-paper.jpg"
WRITTEN = OLD / "calibration-numbers.jpg"
STUDY = ROOT / "study"
STUDY.mkdir(exist_ok=True)
FONT = os.environ.get("PERSONAL_INK_FONT", "msyh.ttc")

def gray(image):
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

def attenuation(image):
    y = gray(image)
    support = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    paper = cv2.morphologyEx(y, cv2.MORPH_CLOSE, support)
    paper = np.maximum(cv2.GaussianBlur(paper, (0, 0), 4), 1)
    return np.clip(1-y/paper, 0, 1)

def clean(a, threshold=.115):
    bw = np.uint8(a>threshold)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw,8)
    sizes = stats[:,cv2.CC_STAT_AREA]
    keep = np.isin(lab,np.flatnonzero((np.arange(n)>0)&(sizes>=3))).astype(np.uint8)
    soft = cv2.dilate(keep,np.ones((3,3),np.uint8))
    return np.where(soft>0, np.maximum(0,(a-.018)/.982), 0).astype(np.float32)

def crop_ink(arr, rect, threshold=.115):
    x0,y0,x1,y1=rect
    a=clean(arr[y0:y1,x0:x1],threshold)
    ys,xs=np.where(a>threshold)
    if len(ys)==0:
        raise ValueError(f"empty crop {rect}")
    l,r=max(0,xs.min()-1),min(a.shape[1],xs.max()+2)
    t,b=max(0,ys.min()-1),min(a.shape[0],ys.max()+2)
    return a[t:b,l:r], [int(x0+l),int(y0+t),int(x0+r),int(y0+b)]

def image_for(a, dark=1):
    return Image.fromarray(np.uint8(np.clip(1-a*dark,0,1)*255))

def intervals(col):
    x=np.flatnonzero(col)
    return [list(map(int,(s[0],s[-1]+1))) for s in np.split(x,np.where(np.diff(x)>1)[0]+1) if len(s)]

# Coordinates relative to the inspected, unscaled excerpts. These come from the old pages only.
STYLE_ROIS = {
    "ds2-4": ((70,198),[
        ("集",(240,34,286,112)),("合",(284,35,326,108)),("元",(362,35,406,105)),("序",(597,31,654,105)),
        ("求",(665,26,718,106)),("并",(845,32,891,105)),("本",(278,172,321,234)),("当",(320,168,360,228)),
        ("作",(421,164,477,227)),("留",(425,309,473,367)),("空",(911,210,957,257)),
        ("结",(931,149,977,206)),("果",(974,147,1028,212)),("等",(328,310,377,372))]),
    "prob-1": ((65,235),[
        ("样",(71,80,119,138)),("本",(119,78,155,137)),("点",(155,78,198,137)),("点",(353,81,397,132)),
        ("数",(396,76,445,137)),("偶",(442,78,502,136)),("数",(504,76,552,136)),
        ("次",(150,149,200,207)),("点",(375,225,416,279)),("次",(802,225,852,279)),("内",(613,390,657,433))]),
    "prob-4": ((40,260),[
        ("病",(77,35,120,90)),("否",(404,34,444,89)),("查",(488,31,534,89)),
        ("即",(433,112,484,158)),("未",(926,178,959,226)),("但",(1042,175,1088,225))]),
    "ds4-4": ((35,165),[
        ("目",(100,35,126,84)),("标",(125,35,167,85)),("为",(164,36,198,84)),
        ("的",(176,101,208,145)),("数",(210,87,247,141)),("值",(246,91,294,145)),
        ("式",(163,156,203,202)),("算",(92,155,128,207))])}

def old_style():
    result=[]
    for page,((ox,oy),entries) in STYLE_ROIS.items():
        photo=Image.open(OLD/(page+".png")).convert("RGB")
        a=attenuation(photo)
        if page.startswith("prob"):
            # Remove long rules, including pale blue fringes at glyph boundaries.
            rgb=np.asarray(photo).astype(np.float32)
            blue=(rgb[:,:,2]-rgb[:,:,0]>10)&(rgb[:,:,1]-rgb[:,:,0]>3)
            a[blue]=0
            dark=np.uint8(a>.12)
            rule=cv2.morphologyEx(dark,cv2.MORPH_OPEN,np.ones((1,71),np.uint8))
            a[cv2.dilate(rule,np.ones((2,1),np.uint8))>0]=0
        for label,rect in entries:
            x0,y0,x1,y1=rect
            ink,bounds=crop_ink(a,(ox+x0,oy+y0,ox+x1,oy+y1))
            result.append((page,label,ink,bounds))
    return result

DIG_ROWS=[(237,279),(325,374),(417,463),(511,559),(602,659)]
CODE_ROWS=[(278,324),(375,417),(464,512),(560,607),(659,714)]
CODE_KEYS=["p","=","p2","->","next",";"]
CODE_SPLITS=[
    [42,95,120,155,194,272,306],
    [37,85,123,151,188,272,302],
    [38,80,110,146,185,272,306],
    [35,78,105,137,173,252,283],
    [32,68,96,126,160,241,277]]

def five_groups():
    img=Image.open(WRITTEN).convert("RGB")
    original=np.asarray(img)
    assert original.shape[:2]==(1706,1280),original.shape
    a=attenuation(img)
    result=[]
    for i,((dy0,dy1),(cy0,cy1),cxs) in enumerate(zip(DIG_ROWS,CODE_ROWS,CODE_SPLITS)):
        area=a[dy0:dy1,30:390]
        profile=clean(area).max(axis=0)>.12
        groups=intervals(profile)
        while len(groups)>10:
            gaps=[groups[j+1][0]-groups[j][1] for j in range(len(groups)-1)]
            j=int(np.argmin(gaps))
            groups[j:j+2]=[[groups[j][0],groups[j+1][1]]]
        if len(groups)!=10:
            raise ValueError(f"digit row {i+1}: {groups}")
        tokens={}
        for j,(l,r) in enumerate(groups):
            tokens[str(j)]=crop_ink(a,(30+l-2,dy0,30+r+2,dy1))
        for k,l,r in zip(CODE_KEYS,cxs[:-1],cxs[1:]):
            tokens[k]=crop_ink(a,(l,cy0,r,cy1))
        result.append(tokens)
    return result

def charts():
    records=old_style()
    cols=8; sz=86
    board=Image.new("RGB",(cols*sz,((len(records)+cols-1)//cols)*89),"#e4e8e9")
    draw=ImageDraw.Draw(board); font=ImageFont.truetype(FONT,13)
    for i,(page,label,ink,b) in enumerate(records):
        x=i%cols*sz;y=i//cols*89
        item=image_for(ink,1.4);item.thumbnail((67,63))
        board.paste(item,(x+7,y+4));draw.text((x+4,y+65),f"{i} {label}",fill="#223338",font=font)
    board.save(STUDY/"style-qa.png")
    groups=five_groups()
    keys=list(groups[0]); ws=[42]*10+[48,40,48,60,102,42]
    chart=Image.new("RGB",(sum(ws)+25,5*58+26),"#e5e9e9");draw=ImageDraw.Draw(chart)
    for i,g in enumerate(groups):
        x=23;draw.text((3,i*58+23),str(i+1),fill="black",font=font)
        for k,w in zip(keys,ws):
            ink,b=g[k];item=image_for(ink,1.3)
            chart.paste(item,(x+(w-item.width)//2,27+i*58+(45-item.height)//2));x+=w
    x=23
    for k,w in zip(keys,ws):
        draw.text((x+5,2),k,fill="black",font=font);x+=w
    chart.save(STUDY/"five-qa.png")
    print("style",len(records),"real digit / code boxes",len(keys)*len(groups))
    for i,g in enumerate(groups,1):
        print(i,{k:g[k][1] for k in keys})
if __name__=="__main__":
    charts()

