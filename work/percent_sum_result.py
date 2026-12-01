"""Calibrate percentage arithmetic on two photographed lines and evaluate the three remaining lines."""
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from itertools import combinations
import json
from shutil import copyfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from expression_measure import save_score
from expression_result import crop_on_photo
from extended_ink import EXPRESSION_DIR, NUMBERED_SET_DIR, OPERATOR_DIR, PERCENT_STUDY, SAMPLES
from generate_text import one_page
from ink_samples import OLD, ROOT, STUDY, attenuation, crop_ink, image_for
from old_symbols import selected_ink
from operator_study import PAPER, save_json
from paper_render import OUT, mask_data
from percent_result import NEXT_SEED as SUM_SEED, NEXT_TEXT as SUM_TEXT
from percent_sum_measure import BLIND, DIGEST, LAB, UNITS, readings, score, verify_blind
from round2_figures import font
from round2_freeze import dump_trace, sha
from round3_score import joint, load_trace
from set_measure import observed_rows
from set_result import gap_styles

GRID=OUT/"百分数等式五遍亲笔与预测对照.png"
PAGE=OUT/"百分数等式校准后信纸试写.png"
NEXT_DIR=LAB.parent/"probability-percent-blind"
NEXT_TEXT="P(A)=50%，P(B)=25%"
NEXT_SEED=2026113028
NEXT_PREVIEW=OUT/"概率式与中文逗号试写预测.png"


def fit(rows):
    assert len(rows)==2
    bank=defaultdict(list);bottom=defaultdict(list);parts=defaultdict(list);gaps=defaultdict(list)
    slopes=[];spans=[]
    for row in rows:
        assert tuple(item[0] for item in row)==UNITS
        info=readings(row);boxes=np.array(info["boxes"])
        x=(boxes[:,0]+boxes[:,2])/2;digits=[1,4,7]
        slope=float(np.median([(boxes[j,3]-boxes[i,3])/(x[j]-x[i]) for i,j in combinations(digits,2)]))
        base=float(np.median(boxes[digits,3]-slope*(x[digits]-x[1])))
        spans.append(info["width"]);slopes.append(slope)
        for start,end,label in ((0,1,"②"),(1,3,"50%"),(3,4,"="),(4,6,"25%"),(6,7,"+"),(7,9,"25%")):
            samples=row[start:end];ink,_=joint(samples)
            l=min(b[0] for _,_,b in samples);t=min(b[1] for _,_,b in samples);h,w=ink.shape
            dy=slope*(l+w/2-x[1]) if start else 0.
            bank[label].append(mask_data(ink));bottom[label].append(round(t+h-base-dy))
            if end-start>1:
                parts[label].append([dict(c=c,x=b[0]-l,y=b[1]-t,png=mask_data(a)) for c,a,b in samples])
        for key,gap in zip(("marker50","before=","after=","before+","after+"),(info["marker_gap"],*info["operator_gaps"])):
            gaps[key].append(gap)
    result=dict(training_rows=[1,2],training_count=18,photo_sha256=DIGEST,bank=bank,bottom=bottom,parts=parts,
                measured_gaps=gaps,gaps={k:gap_styles(v) for k,v in gaps.items()},
                slope=float(np.median(slopes)),row_slopes=slopes,span=max(spans))
    save_json(LAB/"profile.json",result,keep=True)


def old_notations():
    source=OLD/"prob-2.png";field=attenuation(Image.open(source))
    box=[432,508,618,567];l,t,r,b=box
    raw=field[t:b,l:r]
    # At the dark stroke core each capital P is isolated. Split its blurred edge
    # at the nearest dark-core contour, protecting the neighboring parenthesis.
    count,labels,_,_=cv2.connectedComponentsWithStats(np.uint8(raw>.58),8)
    core_ids=np.arange(1,count)
    distances=np.stack([cv2.distanceTransform(np.uint8(labels!=i),cv2.DIST_L2,5) for i in core_ids])
    nearest=core_ids[distances.argmin(axis=0)]
    bank=defaultdict(list);bottom=defaultdict(list);checks=[]
    board=Image.new("RGB",(580,160),"white");draw=ImageDraw.Draw(board)
    for i,(key,anchors) in enumerate((("P(A)",[(445,558)]),("P(B)",[(543,552),(604,537)]),
                                      ("P",[(445,557)]),("P",[(543,550)]))):
        if key=="P":
            ax,ay=anchors[0];ident=int(nearest[ay-t,ax-l])
            patch=np.where((nearest==ident)&(distances[ident-1]<2.8),raw,0)
        else:patch=selected_ink(field,box,anchors)
        ink,bb=crop_ink(patch,(0,0,r-l,b-t))
        ink=cv2.resize(ink,(round(ink.shape[1]*.72),round(ink.shape[0]*.72)),interpolation=cv2.INTER_AREA)
        bb=[bb[0]+l,bb[1]+t,bb[2]+l,bb[3]+t]
        bank[key].append(mask_data(ink));bottom[key].append(round((bb[3]-568)*.72))
        checks.append(dict(token=key,page=source.name,box=bb,anchors=list(map(list,anchors)),baseline=568,scale=.72))
        view=image_for(ink).resize((ink.shape[1]*2,ink.shape[0]*2),Image.Resampling.LANCZOS)
        board.paste(view,(12+i*146,12));draw.text((12+i*146,108),key,font=font(20),fill="#244a36")
    board.save(LAB/"notation-qa.png")
    save_json(LAB/"notations.json",dict(bank=bank,bottom=bottom,provenance=checks,source_sha256=sha(source)),keep=True)


def montage(original,adapted,actual):
    labels=["动笔前预测","校准后试写",*["亲笔第"+n+"遍" for n in "一二三四五"]]
    strip=[];top=133
    for row in (original,adapted,*actual):
        ink,_=joint(row);im=image_for(ink);im=im.resize((im.width*2,im.height*2),Image.Resampling.LANCZOS)
        m=readings(row);pl,pr=m["operator_gaps"][2:]
        strip.append((im,[m["marker_gap"],m["percent_gaps"][1],m["percent_gaps"][2],f"{pl} / {pr}",m["width"]],max(88,im.height+16)))
    board=Image.new("RGB",(1340,top+sum(s[2] for s in strip)+74),"white")
    d=ImageDraw.Draw(board);dark="#20372d";green="#28634a";muted="#50675b";cols=(796,916,1037,1160,1273)
    d.text((29,15),"同一道百分数等式的五种写法",font=font(35),fill=dark)
    d.text((31,69),"各行对齐圈号，同一比例展示。右侧是透视校正后的纸面像素。",font=font(18),fill=muted)
    for cx,head in zip(cols,("② 到 50","中间 25 到 %","末尾 25 到 %","+ 左 / 右","整行宽")):
        d.text((cx,109),head,font=font(18),fill=green,anchor="mm")
    for i,(label,(im,values,step)) in enumerate(zip(labels,strip)):
        mid=top+step//2;d.line((29,top,1311,top),fill="#d7e2da",width=2 if i in (0,2,4) else 1)
        d.text((30,mid),label,font=font(22),fill=green if i<2 else dark,anchor="lm")
        board.paste(im,(164,mid-im.height//2))
        for cx,value in zip(cols,values):
            d.text((cx,mid),str(value).replace("-","−"),font=font(22),fill=dark,anchor="mm")
        top+=step
    d.text((30,top+19),"前两遍用于调整，后三遍用于检验。负数表示数字和百分号的横向范围重叠。",font=font(17),fill=muted)
    board.save(GRID)


def freeze_next():
    NEXT_DIR.mkdir(exist_ok=True);full=NEXT_DIR/"full.png";tr=NEXT_DIR/"glyphs.npz";file=NEXT_DIR/"prediction.json"
    if file.is_file():
        rec=json.loads(file.read_text(encoding="utf8"))
        assert rec["text"]==NEXT_TEXT and rec["seed"]==NEXT_SEED
        assert [sha(p) for p in (full,tr,NEXT_PREVIEW)]==[rec[k] for k in ("full","trace","close")]
        return rec
    trace=[];one_page(NEXT_TEXT,NEXT_SEED,full,trace=trace,revision=12,paper_name="operators")
    assert [c for c,_,_ in trace]==["P(A)","=","50","%","，","P(B)","=","25","%"]
    dump_trace(tr,trace);edit=crop_on_photo(full,trace,NEXT_PREVIEW)
    sources=[ROOT/"extended_ink.py",ROOT/"generate_text.py",LAB/"profile.json",LAB/"notations.json",
             PERCENT_STUDY/"profile.json",EXPRESSION_DIR/"profile.json",NUMBERED_SET_DIR/"markers.json",
             OPERATOR_DIR/"paper.json",SAMPLES,STUDY/"browser-bank.json",OLD/"prob-2.png",PAPER]
    (NEXT_DIR/"source").mkdir(exist_ok=True)
    for p in sources[:2]:copyfile(p,NEXT_DIR/"source"/p.name)
    rec=dict(created=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),text=NEXT_TEXT,seed=NEXT_SEED,
             full=sha(full),trace=sha(tr),close=sha(NEXT_PREVIEW),edit=edit,
             inputs={str(p.relative_to(ROOT)):sha(p) for p in sources},
             protocol="Measure comma height and spaces on both sides, intact P(A) and P(B), both equals signs and percentages.")
    save_json(file,rec,keep=True);return rec


def main():
    cv2.setNumThreads(2)
    sealed=verify_blind();blind=json.loads((LAB/"blind.json").read_text(encoding="utf8"))
    assert sealed["full"]==blind["original"] and sha(LAB/"observed.npz")==blind["trace_sha256"]
    rows=observed_rows(LAB,UNITS);original=load_trace(BLIND/"glyphs.npz")
    fit(rows[:2]);old_notations()
    adapted=[];one_page(SUM_TEXT,SUM_SEED,PAGE,trace=adapted,revision=12,paper_name="operators")
    assert tuple(x[0] for x in adapted)==UNITS
    dump_trace(LAB/"adapted.npz",adapted)
    pre,post=score(original,rows[2:]),score(adapted,rows[2:])
    edit=crop_on_photo(PAGE,adapted,LAB/"adapted-close.png")
    save_score(LAB/"holdout.json",dict(train=[1,2],held=[3,4,5],held_groups=27,held_gaps=24,before=pre,after=post,photo=edit,
                                     profile_sha256=sha(LAB/"profile.json"),prior_sha256=sealed["full"]))
    montage(original,adapted,rows)
    print("before",pre["errors"],"after",post["errors"])
    print("width",post["pred"]["width"],"gaps",post["pred"]["gaps"],"axes",post["pred"]["axes"])
    rec=freeze_next();print(rec["created"],rec["full"])


if __name__=="__main__":main()
