import json
import os
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
from ink_samples import ROOT, OLD, STUDY, WRITTEN, BLANK, CODE_KEYS, five_groups, gray, attenuation, crop_ink, image_for

DS = Path(os.environ.get("PERSONAL_INK_COURSE_DATA", OLD))
DIGITS = list("0123456789")
CODE = CODE_KEYS
SEEDS = tuple(range(120,144))

def old_bank():
    digit4=attenuation(Image.open(OLD/"ds4-4.png"))
    digit5=attenuation(Image.open(OLD/"ds5-original.png"))
    script=attenuation(Image.open(OLD/"ds3-5.png"))
    bank={k:[] for k in DIGITS+CODE}
    # Two photographed index rows of the fourth assignment, in the native image frame.
    for y0,y1,cuts in [(380,421,[179,222,286,328,369,405,444,482]),
                       (496,545,[176,221,282,323,365,404,447,478])]:
        for digit,left,right in zip('1234567',cuts[:-1],cuts[1:]):
            top=y0+9 if y0==380 and digit in '12' else y0
            bank[digit].append(crop_ink(digit4,(left,top,right,y1))[0])
    for row in (DS/"operit-homework5-written"/"cuts.txt").read_text().splitlines():
        if not row or row.startswith("#"):continue
        key,src,*box=row.split()
        if key.startswith("zero"):
            tok="0"
        elif len(key)>=2 and key[0]=="d" and key[1].isdigit():
            tok=key[1]
        elif key=="pA": tok="p"
        elif key.startswith("ar") and key in ["arA","arB"]: tok="->"
        else:continue
        x,y,w,h=map(int,box)
        field=digit5 if src=="app" else script
        bank[tok].append(crop_ink(field,(x,y,x+w,y+h))[0])
    for k,rect in {"=":(334,746,355,777), "next":(246,738,326,787), ";":(501,739,522,776)}.items():
        bank[k].append(crop_ink(script,rect)[0])
    bank["="].append(crop_ink(script,(208,660,239,692))[0])
    bank["p2"]=bank["p"]
    return bank

def calibrated_bank(rows):
    return {k:[r[k][0] for r in rows] for k in rows[0]}

def shape_mask(a):
    peak=float(np.percentile(a[a>.08],85))
    return np.uint8(a>max(.085,.42*peak))

def bound_mask(a):
    bw=shape_mask(a); ys,xs=np.where(bw>0)
    return int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)

def canvas(a,ref_h=47,fixed_width=160):
    l,t,r,b=bound_mask(a)
    bw=shape_mask(a)[t:b,l:r]
    h,w=bw.shape;scale=ref_h/h
    rw=max(1,round(w*scale))
    pix=cv2.resize(bw.astype(np.float32),(rw,ref_h),interpolation=cv2.INTER_LINEAR)
    out=np.zeros((ref_h+12,max(fixed_width,rw+8)),np.uint8)
    x=(out.shape[1]-rw)//2;out[6:6+ref_h,x:x+rw]=pix>.5
    return out

def outline_pair(a,b):
    aa=canvas(a,fixed_width=240);bb=canvas(b,fixed_width=240)
    def contour(v):
        return v-cv2.erode(v,np.ones((3,3),np.uint8))
    ea,eb=contour(aa),contour(bb)
    da=cv2.distanceTransform(1-ea,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    db=cv2.distanceTransform(1-eb,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    return 100*float((da[eb>0].mean()+db[ea>0].mean())/2/47)

def resized(a,w,h):
    return cv2.resize(a,(int(w),int(h)),interpolation=cv2.INTER_CUBIC).clip(0,1)

def pad_to(a,w,h):
    return np.pad(resized(a,w,h),((8,8),(8,8)))

def between(a,b,weight,w,h):
    # Interpolate neighbouring outlines and their genuine edge density.
    # Optical flow is estimated at twice output size. It preserves closed loops.
    up=2
    p=pad_to(a,w*up,h*up);q=pad_to(b,w*up,h*up)
    p8=np.uint8(p*255);q8=np.uint8(q*255)
    args=(None,.5,3,13,3,5,1.1,0)
    pq=cv2.calcOpticalFlowFarneback(p8,q8,*args)
    yy,xx=np.mgrid[:p.shape[0],:p.shape[1]].astype(np.float32)
    lp=cv2.remap(p,xx-weight*pq[:,:,0],yy-weight*pq[:,:,1],cv2.INTER_CUBIC)
    # Warp one pen mark. Averaging two marks leaves a visible pale second edge.
    peak_p=np.percentile(p[p>.08],88);peak_q=np.percentile(q[q>.08],88)
    density=(1-weight)+weight*peak_q/max(.1,peak_p)
    blend=(lp*density).clip(0,1)[8:-8,8:-8]
    return cv2.resize(blend,(w,h),interpolation=cv2.INTER_AREA).clip(0,1)

def write_one(choices,rng):
    i=int(rng.integers(len(choices)));a=choices[i]
    if len(choices)>1:
        # Find the representation with the closest outline to avoid a doubled pen line.
        ref=shape_thumb(a)
        j=min((j for j in range(len(choices)) if j!=i),key=lambda q:float(np.mean(np.abs(ref-shape_thumb(choices[q])))))
        b=choices[j];t=float(rng.uniform(.14,.34))
    else:
        b=a;t=0.
    ah,aw=a.shape;bh,bw=b.shape
    w=max(3,round((aw*(1-t)+bw*t)*rng.uniform(.97,1.03)))
    h=max(3,round((ah*(1-t)+bh*t)*rng.uniform(.97,1.03)))
    return between(a,b,t,w,h) if t else resized(a,w,h)

def shape_thumb(a):
    m=shape_mask(a).astype(np.float32)
    return cv2.resize(m,(28,32),interpolation=cv2.INTER_AREA)

def compose_line(glyphs, keys, layout=None, rng=None):
    layers=[]
    if layout is None:
        x=4
        for k in keys:
            v=glyphs[k];h,w=v.shape
            layers.append((x,44-h,v))
            x+=w+7
    else:
        x0=layout[keys[0]][1][0];y0=min(layout[k][1][1] for k in keys)
        x=4;prev_right=None
        for k in keys:
            v=glyphs[k];h,w=v.shape;b=layout[k][1]
            if prev_right is not None:
                x+=max(1,round((b[0]-prev_right)*rng.uniform(.88,1.12)))
            baseline=b[3]-y0
            layers.append((x,8+baseline-h+int(rng.integers(-1,2)),v))
            x+=w;prev_right=b[2]
    left=min(i[0] for i in layers);top=min(i[1] for i in layers)
    width=max(x+v.shape[1] for x,y,v in layers)-left
    height=max(y+v.shape[0] for x,y,v in layers)-top
    out=np.zeros((height+6,width+6),np.float32)
    for x,y,v in layers:
        x=x-left+3;y=y-top+3
        t=out[y:y+v.shape[0],x:x+v.shape[1]]
        np.maximum(t,v,out=t)
    return out

def line_for(bank,keys,seed,layout=None):
    rng=np.random.default_rng(seed);glyphs={k:write_one(bank[k],rng) for k in keys}
    return compose_line(glyphs,keys,layout,rng),glyphs

def png_ink(a,path):
    Image.fromarray(np.rint(a*255).astype(np.uint8)).save(path)

def human_facts(rows):
    details=[]
    for row in rows:
        it={}
        for k,(a,b) in row.items():
            l,t,r,s=bound_mask(a)
            it[k]={"w":r-l,"h":s-t,"cx":(b[0]+l+b[0]+r)/2,"bottom":b[1]+s}
        details.append(it)
    return details

def raw_strip(photo,row,keys,pad=5):
    rect=[min(row[k][1][0] for k in keys)-pad,min(row[k][1][1] for k in keys)-pad,
          max(row[k][1][2] for k in keys)+pad,max(row[k][1][3] for k in keys)+pad]
    return photo.crop(tuple(rect))

def main():
    cv2.setNumThreads(1)
    photo=Image.open(WRITTEN).convert("RGB")
    groups=five_groups();train=groups[:4];test=groups[4]
    calibrated=calibrated_bank(train);old=old_bank()
    stats={"seeds":list(SEEDS),"training_rows":[1,2,3,4],"test_row":5,"old_count":{k:len(v) for k,v in old.items()}}
    for label,bank in [("old",old),("cal",calibrated)]:
        by_key={k:[] for k in DIGITS+CODE}
        for seed in SEEDS:
            rng=np.random.default_rng(seed)
            for k in by_key:
                g=write_one(bank[k],rng)
                by_key[k].append(outline_pair(g,test[k][0]))
        stats[label]={k:float(np.mean(v)) for k,v in by_key.items()}
        stats[label]["digit_mean"]=float(np.mean([stats[label][k] for k in DIGITS]))
        stats[label]["code_token_mean"]=float(np.mean([stats[label][k] for k in CODE]))
    stats["human"]={k:float(np.mean([outline_pair(r[k][0],test[k][0]) for r in train])) for k in DIGITS+CODE}
    stats["human"]["digit_mean"]=float(np.mean([stats["human"][k] for k in DIGITS]))
    stats["human"]["code_token_mean"]=float(np.mean([stats["human"][k] for k in CODE]))
    stats["facts"]=human_facts(groups)
    # Freeze specific visual rows separately from the multi-seed comparison.
    for i in range(3):
        for name,keys in [("digits",DIGITS),("code",CODE)]:
            layer,_=line_for(calibrated,keys,740+i*41+(name=="code"),train[(i+2)%4])
            png_ink(layer,STUDY/f"cal-{name}-{i}.png")
    for name,keys in [("digits",DIGITS),("code",CODE)]:
        base,_=line_for(old,keys,740+(name=="code"))
        png_ink(base,STUDY/f"old-{name}.png")
        raw_strip(photo,test,keys).save(STUDY/f"held-{name}.png")
    (STUDY/"digit-metrics.json").write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding="utf8")
    print({s:(stats[s]["digit_mean"],stats[s]["code_token_mean"]) for s in ("old","cal","human")})
    for k in DIGITS+CODE:
        print(k,len(old[k]),*(round(stats[s][k],2) for s in ("old","cal","human")))
    board=Image.new("RGB",(700,4*82),"white")
    d=ImageDraw.Draw(board)
    for i in range(4):
        for j,(name,keys) in enumerate([("digits",DIGITS),("code",CODE)]):
            if i==3:im=raw_strip(photo,test,keys)
            elif i==0:im=image_for(np.array(Image.open(STUDY/f"old-{name}.png"))/255)
            else:im=image_for(np.array(Image.open(STUDY/f"cal-{name}-{i-1}.png"))/255)
            board.paste(im,(5+j*365,i*82+20))
        d.text((8,i*82),["old","cal-0","cal-1","holdout"][i],fill="black")
    board.save(STUDY/"lines-qa.png")
if __name__=="__main__":main()

