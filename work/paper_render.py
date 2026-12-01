from io import BytesIO
import base64
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageFilter
from ink_samples import ROOT, STUDY, BLANK, WRITTEN, five_groups, gray, attenuation, clean
from chinese_trial import FWD, REV, segment, calibrate, write_sentence, model_ink
from experiment import calibrated_bank, write_one, shape_mask, bound_mask

OUT=ROOT.parent/"outputs"
OUT.mkdir(exist_ok=True)
PHOTO_NAME="信纸实拍合成样张.png"

def ruling(gray_photo,xs,lo,hi):
    smooth=cv2.GaussianBlur(gray_photo,(9,1),1.8)
    broad=cv2.GaussianBlur(smooth,(1,0),4.2)
    contrasts=broad-smooth
    out=[]
    for x in xs:
        column=contrasts[lo:hi,x-3:x+4].mean(axis=1)
        imax=np.argmax(column)
        midd=np.arange(max(0,imax-2),min(len(column),imax+3))
        w=np.maximum(0,column[midd]-column[imax]*.10)
        out.append(lo+np.average(midd,weights=w))
    return np.asarray(out)

def get_scene():
    photo=Image.open(BLANK).convert("RGB")
    y=gray(photo);w,h=photo.size
    u=np.linspace(0,1,53)
    left=(78,43);right=(1144,1131)
    top=ruling(y,np.rint(left[0]+u*(right[0]-left[0])).astype(int),235,277)
    bot=ruling(y,np.rint(left[1]+u*(right[1]-left[1])).astype(int),1527,1556)
    # The extreme tips of a short printed rule are faint. Use the adjacent interior gradients there.
    top[0]=2*top[1]-top[2];top[-1]=2*top[-2]-top[-3]
    bot[0]=2*bot[1]-bot[2];bot[-1]=2*bot[-2]-bot[-3]
    top=np.convolve(np.pad(top,1,mode="edge"),[.2,.6,.2],mode="valid")
    bot=np.convolve(np.pad(bot,1,mode="edge"),[.2,.6,.2],mode="valid")
    sm=cv2.GaussianBlur(y,(0,0),21)
    lev=np.percentile(sm[350:1460,110:1090],[5,50,95])
    geom={"w":w,"h":h,"left":left,"right":right,"x":u.tolist(),"top":top.round(3).tolist(),"bot":bot.round(3).tolist(),
          "uv_width":1066,"uv_height":1285,
          "blurred_paper_luminance_p5_p50_p95":lev.round(2).tolist(),
          "top_curve_px":round(float(np.max(np.abs(top-(top[0]*(1-u)+top[-1]*u)))),2),
          "bottom_curve_px":round(float(np.max(np.abs(bot-(bot[0]*(1-u)+bot[-1]*u)))),2)}
    return photo,geom

def srgb_to_linear(x):
    return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def linear_to_srgb(x):
    return np.where(x<=.0031308,x*12.92,1.055*np.maximum(x,0)**(1/2.4)-.055)

def ink_spectrum():
    rgb=np.asarray(Image.open(WRITTEN).convert("RGB"),np.float32)[237:606,36:367]/255
    se=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(23,23))
    background=cv2.GaussianBlur(cv2.morphologyEx(rgb,cv2.MORPH_CLOSE,se),(0,0),3)
    a=1-rgb.mean(axis=2)/np.maximum(.1,background.mean(axis=2))
    mask=a>.34
    ratio=np.clip(srgb_to_linear(rgb[mask])/np.maximum(srgb_to_linear(background[mask]),.01),.025,.996)
    density=-np.log(ratio)
    coeff=np.median(density/np.mean(density,axis=1,keepdims=True),axis=0)
    return coeff.tolist(),float(np.median(background[mask]))

def projected_ink(layer,g):
    hh,ww=g["h"],g["w"];Y,X=np.mgrid[:hh,:ww].astype(np.float32)
    top=np.asarray(g["top"]);bot=np.asarray(g["bot"]);xs=np.asarray(g["x"])
    v=(Y-top.mean())/(bot.mean()-top.mean())
    rules=np.asarray(g["rules"],np.float32) if "rules" in g else None
    for _ in range(3):
        left=g["left"][0]*(1-v)+g["left"][1]*v
        right=g["right"][0]*(1-v)+g["right"][1]*v
        u=(X-left)/(right-left)
        if rules is None:
            a=np.interp(u,xs,top);b=np.interp(u,xs,bot)
            v=(Y-a)/(b-a)
        else:
            last=len(rules)-1
            row=np.clip(np.floor(v*last).astype(np.int32),0,last-1)
            col=np.clip(u,0,1)*(rules.shape[1]-1)
            knot=np.minimum(col.astype(np.int32),rules.shape[1]-2);fraction=col-knot
            a=rules[row,knot]*(1-fraction)+rules[row,knot+1]*fraction
            b=rules[row+1,knot]*(1-fraction)+rules[row+1,knot+1]*fraction
            v=(row+(Y-a)/(b-a))/last
    return cv2.remap(layer,(u*g["uv_width"]).astype(np.float32),(v*g["uv_height"]).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)

def render(photo,a,g):
    bg=np.asarray(photo,np.float32)/255.;p=g["ref_paper"]
    trans=srgb_to_linear(np.maximum(0,(1-a)*p))/srgb_to_linear(np.array(p))
    trans=trans[:,:,None]**np.array(g["spectrum"],dtype=np.float32)
    rgb=linear_to_srgb(srgb_to_linear(bg)*trans)
    arr=np.uint8(np.rint(np.clip(rgb,0,1)*255))
    return Image.fromarray(arr)

def ink_at(layer,ink,x,y):
    h,w=ink.shape
    dest=layer[y:y+h,x:x+w]
    np.maximum(dest,ink,out=dest)

def sample_scene():
    photo,g=get_scene()
    g["spectrum"],g["ref_paper"]=ink_spectrum()
    plane=np.zeros((g["uv_height"]+1,g["uv_width"]+1),np.float32)
    cal=calibrate(segment()[:2])
    # A new arrangement. The second line has never appeared as a complete line in the references.
    texts=[(REV,1258,28,26),("回到原位，向前移动",4480,27,84),(FWD,6611,29,145)]
    for line,seed,x,y in texts:
        ink_at(plane,write_sentence(line,cal,seed),x,y)
    for i,(name,x,y) in enumerate([("digits",27,233),("code",30,280),("digits",28,354),("code",28,400)]):
        a=np.asarray(Image.open(STUDY/f"cal-{name}-{i//2}.png"),np.float32)/255
        ink_at(plane,a,x,y)
    alpha=projected_ink(plane,g);result=render(photo,alpha,g)
    result.save(OUT/PHOTO_NAME,optimize=True)
    original=np.array(photo);dp=np.any(original!=np.array(result),axis=-1)
    ys,xs=np.where(dp)
    assert np.count_nonzero(dp&(alpha==0))==0
    assert np.all(np.asarray(g["bot"])-np.asarray(g["top"])>1100)
    diff={"changed_pixels":int(dp.sum()),"outside_alpha":int(np.count_nonzero(dp&(alpha==0))),
          "bbox":[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)],"total_pixels":int(dp.size)}
    state={"geometry":g,"edit_verification":diff,"photo":PHOTO_NAME,"captions":[t[0] for t in texts]}
    (STUDY/"scene.json").write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding="utf8")
    result.crop((59,261,654,731)).save(STUDY/"photo-detail.png")
    print("paper",g["top_curve_px"],g["bottom_curve_px"],g["blurred_paper_luminance_p5_p50_p95"],"spectrum",g["spectrum"],"ref",g["ref_paper"],diff)
    return photo,result,g

def mask_data(a):
    img=Image.fromarray(np.rint(np.clip(a,0,1)*255).astype(np.uint8))
    f=BytesIO();img.save(f,format="PNG",optimize=True)
    return base64.b64encode(f.getvalue()).decode("ascii")

def make_font():
    rng=np.random.default_rng(9271);rows=segment();cal=calibrate(rows[:2]);digit=calibrated_bank(five_groups()[:4])
    bank={};encoding={"p2":"p2","->":"→","next":"next",";":";"}
    for c,src in {**cal[0],**digit}.items():
        bank[encoding.get(c,c)]=[mask_data(write_one(src,rng)) for _ in range(6)]
    mods=json.loads((STUDY/"chinese-paths.json").read_text(encoding="utf8"))["variants"]
    for c in "数值":
        bank[c]=[mask_data(model_ink(m["glyphs"][c],39)) for m in mods]
    samples={k:[float(x) for x in v] for k,v in cal[1].items()}
    spacing={"pairs":{k[0]+k[1]:[float(n) for n in v] for k,v in cal[2].items()},
             "normal":[float(n) for n in cal[3][0]],"comma":[float(n) for n in cal[3][1]],
             "aftercomma":[float(n) for n in cal[3][2]],"bottom":samples}
    (STUDY/"browser-bank.json").write_text(json.dumps({"bank":bank,"spacing":spacing},ensure_ascii=False,separators=(",",":")),encoding="utf8")

if __name__=="__main__":
    cv2.setNumThreads(1)
    sample_scene()
    make_font()

