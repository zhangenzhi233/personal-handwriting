"""Calibrate set notation on the first two lines, then score and present the three held lines."""
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import json
from shutil import copyfile

import numpy as np
from PIL import Image, ImageDraw

from division_result import SET_LAB, SET_SEED, SET_TEXT
from experiment import shape_mask
from expression_measure import save_score
from expression_result import crop_on_photo
from extended_ink import SET_DIR, SAMPLES, set_gap_keys, set_letter_slot
from generate_text import one_page
from ink_samples import ROOT, image_for
from operator_study import PAPER, save_json
from paper_render import OUT, mask_data
from round2_figures import font
from round2_freeze import dump_trace, sha
from round3_score import joint, load_trace
from set_measure import PHOTO_SHA, check_prediction, layout, observed_rows, score

GRID=OUT/"集合算式五遍亲笔与预测对照.png"
PAGE=OUT/"集合算式校准后信纸试写.png"
NEXT_DIR=SET_DIR.parent/"numbered-sets-blind"
NEXT_TEXT="① B∩(A∪B)=B"
NEXT_SEED=2026113019
NEXT_PREVIEW=OUT/"带圈序号集合式预测.png"


def gap_styles(values):
    return np.floor(np.quantile(values,[0,.5,1])+.5).astype(int).tolist()


def middle_inset(mask):
    # A long lower-left swash can reach beneath the equals sign without reducing the space at mid-height.
    y,x=np.where(shape_mask(mask))
    frac=(y-y.min())/max(1,int(y.max()-y.min()))
    return int(x[(frac>=.25)&(frac<=.72)].min()-x.min())


def fit(rows,*,directory=SET_DIR,photo_sha=PHOTO_SHA,numbered=False):
    assert len(rows)==2
    banks=defaultdict(list);offsets=defaultdict(list);slots=defaultdict(list)
    gaps=defaultdict(list); slopes=[];widths=[];marker_gaps=[];band_gaps=[];rhs_insets=[]
    for row in rows:
        info=layout(row);boxes=np.asarray(info["boxes"]);x=(boxes[:,0]+boxes[:,2])/2
        letters=[i for i,(c,_,_) in enumerate(row) if c.isascii() and c.isalpha()]
        # Estimate the baseline from letter bottoms. Subtract its slope before collecting glyph offsets.
        slope=float(np.median([(boxes[j,3]-boxes[i,3])/(x[j]-x[i])
                   for i in letters for j in letters if x[j]-x[i]>.3*info["width"]]))
        first=1 if numbered else 0
        dy=slope*(x-x[first]);dy[:first]=0
        base=np.median(boxes[letters,3]-dy[letters])
        if numbered:
            marker_gaps.append(info["gaps"][0])
            assert row[-2][0]=="=" and row[-1][0]=="B" and row[0][0]=="①"
            band_gaps.append(info["gaps"][-1]+middle_inset(row[-1][1]))
            rhs_insets.append(middle_inset(np.rint(row[-1][1]*255)/255))
        slopes.append(slope);widths.append(info["width"])
        for i,(c,ink,(_,_,_,b)) in enumerate(row):
            if c.isalpha():
                prev=row[i-1][0] if i>first else None
                slots[c+"."+set_letter_slot(prev)].append(len(banks[c]))
            banks[c].append(mask_data(ink));offsets[c].append(round(b-base-dy[i]))
            if i>first:
                for key in set_gap_keys(row[i-1][0],c):gaps[key].append(info["gaps"][i-1])
    # Only split a letter by position when at least two positions have repeated examples.
    slots={k:v for k,v in slots.items() if len(v)>=2 and sum(tag[0]==k[0] and len(ix)>=2 for tag,ix in slots.items())>=2}
    styles={key:gap_styles(vals) for key,vals in gaps.items()}
    profile=dict(training_rows=[1,2],training_count=sum(map(len,banks.values())),photo_sha256=photo_sha,
        bank=banks,bottom=offsets,slots=slots,gaps=styles,measured_gaps=gaps,
        slope=float(np.median(slopes)),row_slopes=slopes,span=max(widths))
    if numbered:
        profile.update(marker_gap=gap_styles(marker_gaps),rhs_band_gap=gap_styles(band_gaps),rhs_insets=rhs_insets)
    assert profile["training_count"]==(20 if numbered else 18)
    save_json(directory/"profile.json",profile,keep=True)
    return profile


def montage(before,after,rows,*,numbered=False,path=GRID):
    entries=[]
    labels=["收图前预测","校准后试写"]+["亲笔第"+ch+"遍" for ch in "一二三四五"]
    for label,row in zip(labels,[before,after,*rows]):
        mask,_=joint(row);im=image_for(mask)
        im=im.resize((round(im.width*2.2),round(im.height*2.2)),Image.Resampling.LANCZOS)
        l=layout(row);s=l["signs"]
        values=([l["gaps"][0],s["∩"]["height"],s["∪"]["height"]] if numbered else
                [s["∪"]["height"],s["∩"]["height"]])+[l["width"]]
        entries.append((label,im,values,max(85,im.height+16)))
    top=157;board=Image.new("RGB",(1180,top+sum(q[-1] for q in entries)+61),"white")
    dr=ImageDraw.Draw(board);dark="#22382e";green="#275e48";muted="#52685c";rule="#d5e0d8"
    dr.text((32,18),"带圈序号集合式的五遍亲笔" if numbered else "集合算式的五遍亲笔",font=font(36),fill=dark)
    start="圈号" if numbered else "第一个 A"
    dr.text((33,74),f"各行按{start}对齐，字形、间距与倾斜保留原比例。右侧单位为校正后的纸面像素。",font=font(18),fill=muted)
    numbers=[783,895,989,1095] if numbered else [773,907,1080]
    headers=["① 到 B","∩ 高","∪ 高","整行宽"] if numbered else ["∪ 高","∩ 高","整行宽"]
    for xpos,name in zip(numbers,headers):
        dr.text((xpos,129),name,font=font(22),fill=green,anchor="mm")
    for index,(label,im,values,h) in enumerate(entries):
        middle=top+h//2
        dr.line((33,top,1148,top),fill=rule,width=2 if index in (0,2,4) else 1)
        dr.text((34,middle),label,font=font(21),fill=green if index<2 else dark,anchor="lm")
        board.paste(im,(191,middle-im.height//2))
        for x,num in zip(numbers,values):
            dr.text((x,middle),str(num),font=font(23),fill=dark,anchor="mm")
        top+=h
    dr.text((33,top+13),"第一、二遍用于校准，第三、四、五遍用于检验。",font=font(17),fill=muted)
    board.save(path)


def freeze_next():
    NEXT_DIR.mkdir(exist_ok=True)
    full=NEXT_DIR/"full.png";trace=NEXT_DIR/"glyphs.npz";manifest=NEXT_DIR/"prediction.json"
    if manifest.is_file():
        rec=json.loads(manifest.read_text(encoding="utf8"))
        assert rec["text"]==NEXT_TEXT and rec["seed"]==NEXT_SEED
        assert [sha(p) for p in (full,trace,NEXT_PREVIEW)]==[rec[k] for k in ("full","trace","close")]
        return rec
    marks=[];one_page(NEXT_TEXT,NEXT_SEED,full,trace=marks,revision=9,paper_name="operators")
    assert "".join(v[0] for v in marks)==NEXT_TEXT.replace(" ","")
    dump_trace(trace,marks);edit=crop_on_photo(full,marks,NEXT_PREVIEW)
    sources=[ROOT/"extended_ink.py",ROOT/"generate_text.py",SET_DIR/"profile.json",SAMPLES,PAPER]
    (NEXT_DIR/"source").mkdir(exist_ok=True)
    for p in sources[:2]:copyfile(p,NEXT_DIR/"source"/p.name)
    rec=dict(created=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),text=NEXT_TEXT,
        seed=NEXT_SEED,full=sha(full),trace=sha(trace),close=sha(NEXT_PREVIEW),edit=edit,
        inputs={str(p.relative_to(ROOT)):sha(p) for p in sources},
        protocol="Check circled item height and spacing, B at the ends, and the swapped set operators against five repeats before fitting.")
    save_json(manifest,rec,keep=True)
    return rec


def main():
    sealed=check_prediction();probe=json.loads((SET_DIR/"blind.json").read_text(encoding="utf8"))
    assert probe["frozen_sha256"]==sealed["full"] and probe["observed_sha256"]==sha(SET_DIR/"observed.npz")
    rows=observed_rows();fit(rows[:2])
    before=load_trace(SET_LAB/"glyphs.npz");after=[]
    one_page(SET_TEXT,SET_SEED,PAGE,trace=after,revision=9,paper_name="operators")
    dump_trace(SET_DIR/"adapted.npz",after)
    photo=crop_on_photo(PAGE,after,SET_DIR/"adapted-close.png")
    pre,post=score(before,rows[2:]),score(after,rows[2:])
    result=dict(train=[1,2],held=[3,4,5],held_symbols=27,held_intervals=24,
                before=pre,after=post,photo=photo,profile_sha256=sha(SET_DIR/"profile.json"))
    save_score(SET_DIR/"holdout.json",result)
    montage(before,after,rows)
    print("held",pre["errors"],post["errors"])
    print("width",pre["pred"]["width"],post["pred"]["width"],"new signs",post["pred"]["signs"])
    rec=freeze_next()
    print("sealed",rec["created"],rec["text"],rec["full"])


if __name__=="__main__":main()
