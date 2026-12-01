"""Compare the two handwritten 闪 in each new line with their sealed prediction."""
from itertools import combinations

import cv2
import numpy as np
from PIL import Image, ImageDraw

from experiment import bound_mask, outline_pair, shape_mask
from ink_samples import OLD, ROOT, image_for
from operator_study import save_json
from review_pages import W, PITCH, detect
from round2_extract import curved_seam
from round2_figures import font
from round2_freeze import dump_trace, sha
from round3_score import ink_box, load_trace
from round8_study import PAD, extract_ink, flatten_rules, layout, read, trim_cell
from round9_result import FREEZE, NEXT as PROMPT, verify_freeze
from round9_study import common_landmarks, measured_ends, recover_mark

LAB=ROOT/"round10"
RAW=OLD/"round10-writing.jpg"
TEXT=PROMPT.rstrip("。")
FLASH=(12,14)
DISPLAY_LEFT=570
CUTS=(
    (45,77,105,132,150,180,191,230,260,295,328,359,385,404),
    (52,84,111,144,165,190,201,234,264,298,328,355,391,409),
    (58,90,118,145,164,197,208,242,269,298,326,357,395,415),
    (64,98,126,155,173,204,214,249,277,304,332,362,398,418),
    (68,101,133,165,180,214,224,259,285,315,342,374,410,429),
)
# Native zoom shows the first 星 tail touching the following 闪's left jamb.
# Keep the jamb with 闪 and flag the contact rather than tracing a new stroke.
TOUCH={1:((11,12),),4:((8,9),),5:((8,9),(9,10),(10,11))}


def clear(n,i):
    return all(i not in pair for pair in TOUCH.get(n,()))


def sealed():
    meta=verify_freeze()
    row=load_trace(FREEZE/"glyphs.npz")
    assert "".join(c for c,_,_ in row)==PROMPT
    assert tuple(i for i,c in enumerate(TEXT) if c=="闪")==FLASH
    return meta,row


def correct_horizontal(flat,matches):
    # A projectivity between two views of the same printed line fixes both
    # ends. Its single free parameter is fitted only to ink from the older text.
    ratios=[];held=[]
    for n in range(1,6):
        m=[k for k in matches if k["line"]==n and k["x"]>60]
        x=np.array([k["x"] for k in m])
        v=(x+np.array([k["dx"] for k in m]))/W;u=x/W
        rho=v*(1-u)/(u*(1-v))
        local=np.median(rho[x<300])
        held.extend(np.abs((local*u/(1+(local-1)*u)-v)[x>=300]*W))
        ratios.append(float(np.median(rho)))
    yy,xx=np.indices(flat.shape[:2],np.float32)
    u=(xx-PAD)/W
    rho=np.interp(yy[:,0]/PITCH,np.arange(1,6),ratios)[:,None]
    mx=PAD+W*rho*u/(1+(rho-1)*u)
    corrected=cv2.remap(flat,mx.astype("f"),yy,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    return corrected,dict(ratios=ratios,withheld_landmarks=len(held),withheld_dx_p90=float(np.percentile(held,90)))


def prepare():
    LAB.mkdir(exist_ok=True)
    image=Image.open(RAW).convert("RGB")
    assert image.size==(1280,1706)
    geom=detect(image,"round10",((106,326,1157,356),(94,1664,1171,1607)))
    ends=measured_ends(image,geom)
    flat,_=flatten_rules(image,geom,np.asarray(ends,float),12)
    old=common_landmarks(extract_ink(flat))
    flat,projective=correct_horizontal(flat,old["matches"])
    alpha=extract_ink(flat);adjusted=common_landmarks(alpha)
    blank=alpha[6*PITCH-40:10*PITCH+10,DISPLAY_LEFT:1066]
    reg=dict(photo=sha(RAW),geometry=geom,tips=ends,alignment=old,projective=projective,adjusted=adjusted,
             blank_core_pixels=int(np.count_nonzero(blank>.31)))
    save_json(LAB/"registration.json",reg)
    Image.fromarray(flat[:6*PITCH,:]).save(LAB/"registered-photo.png")
    np.savez_compressed(LAB/"ink.npz",alpha=alpha[:6*PITCH,:])
    # Both panels keep the printed line to check thin strokes touching it.
    guide=Image.new("RGB",(1010,5*115),"white");draw=ImageDraw.Draw(guide)
    for n in range(1,6):
        base=n*PITCH;top=base-48
        strip=alpha[top:base+10,DISPLAY_LEFT:DISPLAY_LEFT+502]
        raw=Image.fromarray(flat[top:base+10,DISPLAY_LEFT:DISPLAY_LEFT+502])
        guide.paste(raw.resize((1004,92)),(0,(n-1)*115+19))
        for x in range(0,502,10):
            if x%20==0:draw.text((x*2,(n-1)*115),str(x),font=font(13),fill="#793f33")
            draw.line((x*2,(n-1)*115+14,x*2,(n-1)*115+21),fill="#965e42")
        inds=np.where(strip.max(axis=0)>.28)[0]
        print(n,[(int(g[0]),int(g[-1])) for g in np.split(inds,np.where(np.diff(inds)>1)[0]+1)])
    guide.save(LAB/"guides.png")
    print("geometry",geom["ruler_checks"],geom["ruler_hold_p90_px"],len(old["matches"]),
          old["raw_displacement_p90"],adjusted["raw_displacement_p90"],"blank",reg["blank_core_pixels"])


def extract():
    alpha=np.load(LAB/"ink.npz")["alpha"]
    photo=Image.open(LAB/"registered-photo.png").convert("RGB");rgb=np.asarray(photo)
    board=Image.new("RGB",(15*61,5*81),"#f7f8f4");d=ImageDraw.Draw(board)
    seams_photo=Image.new("RGB",(964,5*107),"white");results=[]
    for n,guides in enumerate(CUTS,1):
        base=n*PITCH;top=base-48;left=DISPLAY_LEFT
        strip=alpha[top:base+13,left:left+486];h=len(strip);yy=np.arange(h)
        borders=[np.full(h,7),*[curved_seam(strip.T,np.full(h,x),5) for x in guides],np.full(h,480)]
        if n==1:borders[12]=np.full(h,355)
        if n==5:borders[9]=np.full(h,282)
        native=photo.crop((left,top,left+482,base+13));p=ImageDraw.Draw(native)
        scores=[]
        for i,s in enumerate(borders[1:-1]):
            shared=np.minimum(strip[yy,s-1],strip[yy,s])
            scores.append(dict(pair=TEXT[i:i+2],pixels=int((shared>.28).sum()),peak=round(float(shared.max()),3)))
            p.line(list(zip(s.tolist(),yy.tolist())),fill="#bf573c",width=1)
        seams_photo.paste(native.resize((964,107),Image.Resampling.NEAREST),(0,(n-1)*107))
        row=[]
        for i,(c,l,r) in enumerate(zip(TEXT,borders,borders[1:])):
            x0=int(l.min());x1=int(r.max());cols=np.arange(x0,x1)[None,:]
            part=strip[:,x0:x1]*((cols>=l[:,None])&(cols<r[:,None]))
            if c=="，":recover_mark(part,rgb,top,left+x0,base)
            a,(x,y,xf,yf)=trim_cell(part)
            box=[left+x0+x-PAD,top+y,left+x0+xf-PAD,top+yf];row.append((c,a,box))
            thumb=image_for(a,1.37);board.paste(thumb,(i*61+(61-thumb.width)//2,(n-1)*81+1))
            d.text((i*61+30,(n-1)*81+70),c,font=font(15),anchor="mm",fill="#294237")
        dump_trace(LAB/f"observed-{n}.npz",row)
        right=ink_box(row[-1])[2]+PAD+3
        tail=alpha[top:base+12,right:PAD+W-5]
        results.append(dict(seams=scores,blank_after_last_flash=tail.shape[1],
                            dark_after_last_flash=int(np.count_nonzero(tail>.3))))
    board.save(LAB/"segments.png");seams_photo.save(LAB/"cuts-on-photo.png")
    save_json(LAB/"segmentation.json",dict(cuts=CUTS,lines=results))
    print("seams",[[s for s in item["seams"] if s["pixels"]] for item in results])


def observed(n):
    r=load_trace(LAB/f"observed-{n}.npz")
    assert "".join(c for c,_,_ in r)==TEXT
    return r


def flash_geometry(mask):
    l,t,r,b=bound_mask(mask);w,h=r-l,b-t
    # The central strip misses the dot, left jamb and right jamb. Follow the
    # ink connected to the middle of 人 up to its tip, excluding the roof.
    x0,x1=round(.40*w),round(.72*w)
    strip=shape_mask(mask)[t:t+int(.72*h),l+x0:l+x1]
    _,labels,_,_=cv2.connectedComponentsWithStats(strip,8)
    anchor=labels[round(.46*h):round(.60*h)]
    ids,counts=np.unique(anchor[anchor>0],return_counts=True)
    yy,xx=np.where(labels==ids[np.argmax(counts)])
    dy=int(yy.min());dx=float(x0+xx[yy<=dy+1].mean())
    return dict(width=w,height=h,person_x=dx,person_y=dy,
                x_fraction=dx/w,y_fraction=dy/h,tip=[float(l+dx),int(t+dy)])


def measure(row,base):
    m=layout(row[:len(TEXT)],base)
    m["flash"]=[flash_geometry(row[i][1]) for i in FLASH]
    return m


def score(pred,lines):
    p=measure(pred,PITCH)
    errors={k:[] for k in ("span","center","gap","outline","flash_outline","frame_width",
                            "person_x_fraction","person_y_fraction","flash_to_le","le_to_flash")}
    for n in lines:
        row=observed(n);m=measure(row,n*PITCH)
        errors["span"].append(abs(p["width"]-m["width"]))
        for i,c in enumerate(TEXT):
            if not clear(n,i):continue
            if c!="，":
                dist=outline_pair(pred[i][1],row[i][1]);errors["outline"].append(dist)
                if i in FLASH:
                    errors["flash_outline"].append(dist)
                    idx=FLASH.index(i);a=p["flash"][idx];b=m["flash"][idx]
                    for key,field in (("frame_width","width"),("person_x_fraction","x_fraction"),
                                      ("person_y_fraction","y_fraction")):
                        errors[key].append(abs(a[field]-b[field]))
            if i+1<len(TEXT) and clear(n,i+1):
                for key,col in (("center","centers"),("gap","gaps")):
                    errors[key].append(abs(p[col][i]-m[col][i]))
                if i in (12,13):errors[("flash_to_le","le_to_flash")[i-12]].append(abs(p["gaps"][i]-m["gaps"][i]))
    return dict(lines=list(lines),prediction=p,mean={k:float(np.mean(v)) for k,v in errors.items()},
                counts={k:len(v) for k,v in errors.items()})


def blind():
    m,row=sealed()
    reg=read(LAB/"registration.json");seg=read(LAB/"segmentation.json")
    assert reg["photo"]==sha(RAW) and reg["blank_core_pixels"]==0
    assert all(v["blank_after_last_flash"]>=55 and v["dark_after_last_flash"]==0 for v in seg["lines"])
    hr=[outline_pair(observed(a)[i][1],observed(b)[i][1]) for a,b in combinations((3,4,5),2) for i in FLASH]
    study=dict(prompt=PROMPT,observed_text=TEXT,observed_terminal_period=[False]*5,
               photo=sha(RAW),frozen=m["sha256"],inputs=len(read(FREEZE/"inputs.json")),
               traces=[sha(LAB/f"observed-{n}.npz") for n in range(1,6)],
               excluded={str(k):[list(t) for t in v] for k,v in TOUCH.items()},
               registration=sha(LAB/"registration.json"),
               actual=[measure(observed(n),n*PITCH) for n in range(1,6)],
               all_five=score(row,range(1,6)),held=score(row,(3,4,5)),
               human_flash_outline=float(np.mean(hr)),human_flash_count=len(hr))
    save_json(LAB/"blind.json",study,keep=True)
    return study


if __name__=="__main__":
    cv2.setNumThreads(2);prepare();extract();blind()
