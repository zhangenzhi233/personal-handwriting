from collections import defaultdict
import json
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ink_samples import STUDY, OLD, FONT, attenuation, crop_ink, image_for
from experiment import write_one, outline_pair, bound_mask, SEEDS, png_ink

FILE = OLD/"calibration-chinese.jpg"
FWD="指针向前移动，指针回到原位"
REV="指针回到原位，指针向前移动"
CUTS=[
    (280,337,[493,537,572,606,642,681,723,746,785,818,853,884,915,956]),
    (338,394,[493,532,571,606,639,680,717,746,783,816,851,882,916,956]),
    (395,447,[495,537,573,608,638,675,712,739,779,819,855,888,918,956]),
    (448,506,[495,537,577,613,642,673,709,742,782,816,849,884,918,956]),
    (508,566,[497,535,574,613,644,673,710,741,780,817,851,881,915,956])]
TEXTS=[FWD,FWD,FWD,REV,REV]

def seam(a,c):
    radius=5; start=c-radius;end=c+radius+1
    stripe=a[:,start:end]
    bias=.011*np.abs(np.arange(-radius,radius+1))
    cost=stripe*9+bias[None,:]
    h,w=cost.shape
    prev=cost[0];back=np.zeros((h,w),np.int32)
    for y in range(1,h):
        pad=np.pad(prev,1,constant_values=np.inf)
        cand=np.stack([pad[:w]+.02,pad[1:w+1],pad[2:]+.02])
        pred=np.argmin(cand,axis=0)-1
        back[y]=pred
        prev=cost[y]+np.min(cand,axis=0)
    pos=int(np.argmin(prev));path=[]
    for y in range(h-1,-1,-1):
        path.append(start+pos);pos+=back[y,pos]
    return np.array(path[::-1],dtype=np.int32)

def segment():
    canvas=attenuation(Image.open(FILE))
    result=[]
    for txt,(y0,y1,bounds) in zip(TEXTS,CUTS):
        a=canvas[y0:y1]
        seams=[seam(a,x) for x in bounds]
        row=[]
        for ch,left,right in zip(txt,seams[:-1],seams[1:]):
            l=int(left.min());r=int(right.max())+1
            xx=np.arange(l,r)[None,:]
            strip=a[:,l:r]*((xx>=left[:,None])&(xx<right[:,None]))
            ink,box=crop_ink(strip,(0,0,strip.shape[1],strip.shape[0]))
            row.append((ch,ink,[l+box[0],y0+box[1],l+box[2],y0+box[3]]))
        result.append(row)
    return result

def model_ink(g,h=42,thick=.061):
    s=4;w=max(12,round(h*g["aspect"]));border=3
    im=np.zeros(((h+2*border)*s,(w+2*border)*s),np.uint8)
    strength=.67
    for st in g["strokes"]:
        pts=(np.asarray(st)*np.array([w-1,h-1])+border)*s
        n=len(pts)
        if n==1:
            cv2.circle(im,tuple(pts[0].round().astype(int)),max(2,round(s*h*thick/2)),round(strength*255),-1,cv2.LINE_AA)
        for j,(aa,bb) in enumerate(zip(pts[:-1],pts[1:])):
            # Velocity is unavailable in still photos; this tapered width is only a rendering choice.
            mid=(j+.5)/max(1,n-1)
            width=h*thick*(.75+.25*np.sin(np.pi*mid))
            cv2.line(im,tuple(aa.round().astype(int)),tuple(bb.round().astype(int)),round(strength*255),max(1,round(width*s)),cv2.LINE_AA)
    return cv2.resize(im.astype(np.float32)/255,(w+2*border,h+2*border),interpolation=cv2.INTER_AREA)

def calibrate(training):
    bank=defaultdict(list);bottom=defaultdict(list);gaps=defaultdict(list)
    normal_gaps=[];clause_gap=[];comma_gap=[]
    for row in training:
        median=np.median([b[3] for c,_,b in row if c!="，"])
        for c,a,b in row:
            bank[c].append(a);bottom[c].append(b[3]-median)
        for (c,_,b),(d,_,v) in zip(row[:-1],row[1:]):
            gap=v[0]-b[2]
            gaps[(c,d)].append(gap)
            if c=="，":clause_gap.append(gap)
            elif d=="，":comma_gap.append(gap)
            else:normal_gaps.append(gap)
    return bank,bottom,gaps,(normal_gaps,comma_gap,clause_gap)

def write_sentence(txt,cal,seed,mode="cal",models=None):
    bank,bottom,gaps,fallback=cal
    rng=np.random.default_rng(seed);layers=[];x=4;prev=""
    for i,ch in enumerate(txt):
        if mode=="cal" or ch=="，":
            ink=write_one(bank[ch],rng)
        else:
            variant=models[int(rng.integers(len(models)))]
            g=variant["glyphs"][ch];ink=model_ink(g,int(rng.integers(34,41)))
        if i:
            gap_group=gaps.get((prev,ch),fallback[2 if prev=="，" else 1 if ch=="，" else 0])
            x+=max(0,int(round(rng.choice(gap_group)+rng.normal(0,.7))))
        btm=float(rng.choice(bottom[ch]))
        y=8+round(47+btm-ink.shape[0]+rng.normal(0,.6))
        layers.append((x,y,ink));x+=ink.shape[1];prev=ch
    w=max(k+g.shape[1] for k,j,g in layers)+4;y0=min(j for k,j,g in layers)-3
    h=max(j+g.shape[0] for k,j,g in layers)-y0+4
    out=np.zeros((h,w),np.float32)
    for k,j,g in layers:
        yy=j-y0;t=out[yy:yy+g.shape[0],k:k+g.shape[1]]
        np.maximum(t,g,out=t)
    return out

def model_only(txt,models,seed):
    # Layout chosen from old work; no geometry, ink, or spacing from the new Chinese page.
    rng=np.random.default_rng(seed);layers=[];x=3
    for ch in txt:
        if ch=="，":
            ink=np.zeros((13,11),np.float32)
            cv2.line(ink,(7,3),(2,10),.52,2,cv2.LINE_AA)
        else:
            g=models[int(rng.integers(len(models)))]["glyphs"][ch]
            ink=model_ink(g,int(rng.integers(33,40)))
        y=(46-ink.shape[0])+int(rng.integers(-1,2))
        layers.append((x,y,ink));x+=ink.shape[1]+(12 if ch=="，" else int(rng.integers(2,6)))
    out=np.zeros((53,x+3),np.float32)
    for x,y,g in layers:
        np.maximum(out[y:y+g.shape[0],x:x+g.shape[1]],g,out=out[y:y+g.shape[0],x:x+g.shape[1]])
    return out

def actual_line(img,row):
    x0=min(b[0] for c,a,b in row);y0=min(b[1] for c,a,b in row)
    x1=max(b[2] for c,a,b in row);y1=max(b[3] for c,a,b in row)
    return img.crop((x0-5,y0-5,x1+5,y1+5))

def main():
    cv2.setNumThreads(1)
    img=Image.open(FILE).convert("RGB")
    rows=segment();cal=calibrate(rows[:2]);mods=json.loads((STUDY/"chinese-paths.json").read_text(encoding="utf8"))["variants"]
    qa=Image.new("RGB",(13*64,5*71+22),"#e0e5e5");d=ImageDraw.Draw(qa);f=ImageFont.truetype(FONT,12)
    for i,row in enumerate(rows):
        for j,(ch,a,b) in enumerate(row):
            p=image_for(a,1.35);x=64*j+2;y=71*i+3
            qa.paste(p,(x,y));d.text((x+4,y+50),ch,font=f,fill="#233638")
        actual_line(img,row).save(STUDY/f"real-zh-{i+1}.png")
    qa.save(STUDY/"zh-segments.png")
    metrics={};perchar=defaultdict(list)
    for ir in (2,3,4):
        row=rows[ir];values=defaultdict(list)
        for j,(c,target,b) in enumerate(row):
            if c=="，":continue
            raw=np.mean([outline_pair(model_ink(g["glyphs"][c]),target) for g in mods])
            calibrated=np.mean([outline_pair(write_one(cal[0][c],np.random.default_rng(seed+31*j)),target) for seed in SEEDS])
            actual=np.mean([outline_pair(t,target) for t in cal[0][c]])
            for k,v in [("sdt",raw),("cal",calibrated),("human",actual)]:values[k].append(float(v))
            perchar[c].append((float(raw),float(calibrated)))
        metrics[str(ir+1)]={k:float(np.mean(v)) for k,v in values.items()}
    metrics["perchar"]={c:np.mean(v,axis=0).round(3).tolist() for c,v in perchar.items()}
    metrics["row_lengths"]=[max(b[2] for _,_,b in row)-min(b[0] for _,_,b in row) for row in rows]
    metrics["common"]={}
    for c in "指针向前移动回到原位":
        dims=[bound_mask(a) for row in rows for ch,a,_ in row if ch==c]
        metrics["common"][c]=[(r-l,b-t) for l,t,r,b in dims]
    for tag,s in [("fwd",FWD),("rev",REV)]:
        png_ink(model_only(s,mods,2461),STUDY/f"sdt-{tag}.png")
        for ix in range(3):
            png_ink(write_sentence(s,cal,1703+53*ix),STUDY/f"cal-zh-{tag}-{ix}.png")
    # Two characters outside the new sheet, from the fourth assignment held out of the SDT bank.
    pair=Image.open(OLD/'ds4-4.png').crop((35+209,165+86,35+299,165+148))
    pair.save(STUDY/"cross-domain-real.png")
    h=Image.new("RGB",(114,65),"white");d=ImageDraw.Draw(h)
    for j,c in enumerate("数值"):
        im=image_for(model_ink(mods[0]["glyphs"][c],43))
        h.paste(im,(3+j*55,8))
    h.save(STUDY/"cross-domain-model.png")
    (STUDY/"zh-metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding="utf8")
    print({k:v for k,v in metrics.items() if k not in ("common","perchar")});print(metrics["perchar"])

if __name__=="__main__":
    main()

