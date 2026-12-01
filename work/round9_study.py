"""Register the recaptured sheet and measure only its five new lines."""
from itertools import combinations

import cv2
import numpy as np
from PIL import Image, ImageDraw

from experiment import outline_pair
from ink_samples import OLD, ROOT, image_for
from operator_study import save_json
from review_pages import N, PITCH, detect
from round2_extract import curved_seam
from round2_figures import font
from round2_freeze import dump_trace, sha
from round3_score import ink_box, load_trace
from round8_result import FREEZE, NEXT as TEXT, source_of, verify_freeze
from round8_study import LAB as PRIOR, PAD, extract_ink, flatten_rules, layout, read, trim_cell

LAB=ROOT/"round9"
RAW=OLD/"round9-writing.jpg"
FIRST_RULE=6
LOOK=(4,10,12)
STAR=(5,6)
CUTS=(
    (76,99,135,160,191,224,259,272,308,342,369,388,422),
    (65,91,128,157,185,216,249,267,302,332,361,380,417),
    (72,98,136,165,192,215,251,269,310,340,367,386,422),
    (78,104,143,171,198,227,259,274,316,348,378,400,430),
    (73,96,132,158,190,222,254,274,318,352,383,403,439),
)
# Close-up inspection of the native line and its ink mask. Also omit the
# two weak, connected-looking tips where a clean assignment is uncertain.
TOUCH={1:((3,4),(9,10)),3:((9,10),),4:((0,1),),5:((0,1),(3,4),(4,5),(9,10))}


def clear(i,n):
    return all(i not in pair for pair in TOUCH.get(n,()))


def sealed():
    meta=verify_freeze()
    tr=load_trace(FREEZE/"glyphs.npz")
    assert meta["sources"]==source_of(tr)
    assert "".join(e[0] for e in tr)==TEXT
    assert tuple(i for i,c in enumerate(TEXT) if c=="看")==LOOK
    return meta,tr


def common_landmarks(alpha):
    # Compare the same physical ink across photographs. Only the upper five
    # old lines participate; no new word or held-out line sets the geometry.
    old=np.load(PRIOR/"registered.npz")["alpha"]
    matches=[]
    for n in range(1,6):
        for ch,a,box in load_trace(PRIOR/f"observed-{n}.npz"):
            if ch=="，":continue
            l,t,r,b=ink_box((ch,a,box));l+=PAD;r+=PAD
            b=min(b,n*PITCH-4)
            top=max(0,t-7);left=max(0,l-14)
            target=alpha[top:b+8,left:r+15]
            patch=old[t:b,l:r]
            response=cv2.matchTemplate(target,patch,cv2.TM_CCOEFF_NORMED)
            _,value,_,(dx,dy)=cv2.minMaxLoc(response)
            if value>=.67:
                matches.append(dict(line=n,x=(l+r)/2-PAD,dx=int(left+dx-l),
                                    dy=int(top+dy-t),correlation=round(value,4)))
    assert len(matches)>=48
    residual=[];ratios=[]
    for n in range(1,6):
        m=[v for v in matches if v["line"]==n]
        x=np.array([v["x"] for v in m]);dx=np.array([v["dx"] for v in m])
        scale,shift=np.polyfit(x,dx,1)
        residual.extend(np.abs(dx-(scale*x+shift)))
        ratios.append(float(1+scale))
    return dict(matches=matches,scales=ratios,horizontal_fit_p90=float(np.percentile(residual,90)),
                raw_displacement_p90=float(np.percentile([np.hypot(v["dx"],v["dy"]) for v in matches],90)))


def measured_ends(im,geom):
    lum=np.asarray(im,dtype="f").mean(axis=2);x=np.arange(im.width)
    tips=[]
    for j,rule in enumerate(geom["rules"]):
        l,r=[np.interp(j/N,[0,1],geom[q]) for q in ("left","right")]
        xs=l+np.asarray(geom["x"])*(r-l)
        y=np.rint(np.interp(x,xs,rule)).astype(int)
        diff=(lum[y-7,x]+lum[y+7,x])/2-lum[y[None,:]+np.arange(-3,4)[:,None],x].min(axis=0)
        line=np.convolve((diff>14).astype(float),np.ones(5),"same")>=4
        first=x[line&(x>l-13)&(x<l+20)][0];last=x[line&(x>r-33)&(x<r+15)][-1]
        tips.append([int(first),int(last)])
    return tips


def prepare():
    LAB.mkdir(exist_ok=True)
    im=Image.open(RAW).convert("RGB")
    assert im.size==(1280,1706)
    geom=detect(im,"round9",((114,209,1242,271),(40,1614,1162,1590)))
    tips=measured_ends(im,geom)
    flat,_=flatten_rules(im,geom,np.array(tips,float),12)
    alpha=extract_ink(flat)
    ref=common_landmarks(alpha)
    blank=alpha[10*PITCH+12:11*PITCH+10,PAD:520]
    save_json(LAB/"registration.json",dict(photo=sha(RAW),geometry=geom,tips=tips,
              control=ref,blank_core_pixels=int((blank>.32).sum()),normalized_pitch=PITCH))
    Image.fromarray(flat[:11*PITCH,:565]).save(LAB/"registered-photo.png")
    np.savez_compressed(LAB/"ink.npz",alpha=alpha)
    guide=Image.new("RGB",(795,5*108),"white");draw=ImageDraw.Draw(guide)
    for j in range(5):
        base=(FIRST_RULE+j)*PITCH
        strip=alpha[base-47:base+10,:505]
        guide.paste(image_for(strip,1.08).resize((758,85)),(0,j*108+17))
        for col in range(0,501,20):
            if col%40==0:draw.text((col*1.5,j*108),str(col),font=font(12),fill="#805641")
            draw.line((col*1.5,j*108+13,col*1.5,j*108+18),fill="#986f52")
        xs=np.where(strip[:43,:505].max(axis=0)>.23)[0]
        print(j+1,[(int(s[0]),int(s[-1])) for s in np.split(xs,np.where(np.diff(xs)>1)[0]+1)])
    guide.save(LAB/"guides.png")
    print("ruling",geom["ruler_checks"],geom["ruler_hold_p90_px"],"common ink",len(ref["matches"]),ref["scales"],ref["raw_displacement_p90"])


def recover_mark(part,flat,top,start,base):
    # Estimate blue-rule intensity from bare pixels immediately beside the
    # punctuation. The bottom of a ring can be darker than this local rule.
    # Only use pixels in the photographed mark's horizontal span.
    rows=np.arange(base-5,base+4)
    _,xs=np.where(part>.32)
    l=int(xs.min())+start;r=int(xs.max())+start
    low=l-1;high=r+2
    blue=flat[rows,:,2].astype("f")
    left=np.median(blue[:,l-7:l-2],axis=1)
    right=np.median(blue[:,r+3:r+8],axis=1)
    xs=np.arange(max(low,start),min(high,start+part.shape[1]))
    w=(xs-(l-5))/(r-l+10)
    bg=left[:,None]*(1-w)+right[:,None]*w
    visible=np.clip((1-blue[:,xs]/np.maximum(bg,1)-.12)/.88,0,1)
    area=np.ix_(rows-top,xs-start)
    part[area]=np.maximum(part[area],visible)


def extract():
    alpha=np.load(LAB/"ink.npz")["alpha"]
    photo=Image.open(LAB/"registered-photo.png").convert("RGB")
    flat=np.asarray(photo)
    board=Image.new("RGB",(14*58,5*75),"#f4f6f2")
    d=ImageDraw.Draw(board)
    overlay=Image.new("RGB",(735,5*95),"white")
    outcomes=[]
    for j,guides in enumerate(CUTS):
        base=(FIRST_RULE+j)*PITCH;top=base-49
        strip=alpha[top:base+12,:492];h=strip.shape[0];yy=np.arange(h)
        # The first 26 columns are outside the writing; row four also has a speck there.
        seams=[np.full(h,26),*[curved_seam(strip.T,np.full(h,c),6) for c in guides],np.full(h,470)]
        raw=photo.crop((0,top,490,base+12))
        marks=ImageDraw.Draw(raw)
        seam_scores=[]
        for i,s in enumerate(seams[1:-1]):
            mid=np.minimum(strip[yy,s-1],strip[yy,s])
            seam_scores.append(dict(pair=TEXT[i:i+2],pixels=int((mid>.28).sum()),maximum=round(float(mid.max()),3)))
            marks.line(list(zip(s.tolist(),yy.tolist())),fill="#c76948",width=1)
        overlay.paste(raw.resize((735,91),Image.Resampling.NEAREST),(0,95*j))
        row=[]
        for i,(ch,l,r) in enumerate(zip(TEXT,seams,seams[1:])):
            start,stop=int(l.min()),int(r.max())
            cols=np.arange(start,stop)[None,:]
            part=strip[:,start:stop]*((cols>=l[:,None])&(cols<r[:,None]))
            if ch in "，。":
                recover_mark(part,flat,top,start,base)
            mask,(x0,y0,x1,y1)=trim_cell(part)
            box=[start+x0-PAD,top+y0,start+x1-PAD,top+y1]
            row.append((ch,mask,box))
            thumb=image_for(mask,1.12)
            board.paste(thumb,(i*58+(58-thumb.width)//2,j*75+3))
            d.text((i*58+29,j*75+61),ch,font=font(15),anchor="mm",fill="#24463a")
        assert len(row)==len(TEXT)
        dump_trace(LAB/f"observed-{j+1}.npz",row)
        outcomes.append(seam_scores)
    board.save(LAB/"segments.png");overlay.save(LAB/"cuts-on-photo.png")
    save_json(LAB/"segmentation.json",dict(cuts=CUTS,boundaries=outcomes))
    print("seams with shared ink",[[s for s in line if s["pixels"]] for line in outcomes])


def base_for(line):
    return (FIRST_RULE+line-1)*PITCH


def observed(n):
    row=load_trace(LAB/f"observed-{n}.npz")
    assert "".join(e[0] for e in row)==TEXT
    return row


def score(pred,lines):
    assert "".join(e[0] for e in pred)==TEXT
    p=layout(pred,PITCH)
    values={key:[] for key in ("outline","centers","gaps","bottom","span","star_comma","comma_next","stop_gap")}
    by_position={i:[] for i,c in enumerate(TEXT) if c not in "，。"}
    for n in lines:
        real=observed(n);m=layout(real,base_for(n))
        values["span"].append(abs(m["width"]-p["width"]))
        for i,c in enumerate(TEXT):
            if not clear(i,n):continue
            if c not in "，。":
                v=outline_pair(pred[i][1],real[i][1]);by_position[i].append(v);values["outline"].append(v)
                values["bottom"].append(abs(m["bottoms"][i]-p["bottoms"][i]))
            if i+1<len(real) and clear(i+1,n):
                for key in ("centers","gaps"):
                    values[key].append(abs(m[key][i]-p[key][i]))
        for k,i in (("star_comma",6),("comma_next",7),("stop_gap",12)):
            if clear(i,n) and clear(i+1,n): values[k].append(abs(m["gaps"][i]-p["gaps"][i]))
    return dict(lines=list(lines),prediction=p,mean={k:float(np.mean(v)) for k,v in values.items()},
                counts={k:len(v) for k,v in values.items()},
                outline_by_position={str(i):dict(n=len(v),mean=float(np.mean(v)) if v else None) for i,v in by_position.items()})


def blind():
    m,p=sealed()
    real=[observed(n) for n in range(1,6)]
    old=read(LAB/"registration.json")
    assert old["photo"]==sha(RAW) and old["blank_core_pixels"]<30
    assert all(ink_box(r[13])[2]-ink_box(r[13])[0]>=7 for r in real)
    same=[outline_pair(real[n-1][i][1],real[k-1][i][1])
          for n,k in combinations((3,4,5),2) for i,c in enumerate(TEXT)
          if c not in "，。" and clear(i,n) and clear(i,k)]
    out=dict(text=TEXT,photo=sha(RAW),frozen=m["sha256"],inputs=len(read(FREEZE/"inputs.json")),
             page_lines=[6,7,8,9,10],observed_period=[True]*5,excluded={str(k):[list(pair) for pair in v] for k,v in TOUCH.items()},
             traces=[sha(LAB/f"observed-{n}.npz") for n in range(1,6)],registration=sha(LAB/"registration.json"),
             actual=[layout(row,base_for(n)) for n,row in enumerate(real,1)],all_five=score(p,range(1,6)),
             held=score(p,(3,4,5)),human_outline=float(np.mean(same)),human_count=len(same))
    save_json(LAB/"blind.json",out,keep=True)
    return out


if __name__=="__main__":
    cv2.setNumThreads(2)
    prepare()
    extract()
    blind()
