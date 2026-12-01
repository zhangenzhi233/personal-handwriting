"""Fit photographed percentage forms on two lines, then test three independent repetitions."""
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import json
from shutil import copyfile

import numpy as np
from PIL import Image, ImageDraw

from expression_measure import save_score
from expression_result import crop_on_photo
from extended_ink import EXPRESSION_DIR, NUMBERED_SET_DIR, OPERATOR_DIR, SAMPLES
from generate_text import one_page
from ink_samples import ROOT, STUDY, image_for
from numbered_result import PERCENT_DIR, PERCENT_SEED, PERCENT_TEXT
from operator_study import PAPER, save_json
from paper_render import OUT, mask_data
from percent_measure import DIGEST, LAB, UNITS, group_prediction, measured_rows, readings, score, verify_blind
from round2_figures import font
from round2_freeze import dump_trace, sha
from round3_score import joint, load_trace
from set_result import gap_styles

GRID=OUT/"百分数不等式五遍亲笔与预测对照.png"
PAGE=OUT/"百分数不等式校准后信纸试写.png"
NEXT_DIR=LAB.parent/"percent-sum-blind"
NEXT_TEXT="② 50%=25%+25%"
NEXT_SEED=2026113025
NEXT_PREVIEW=OUT/"百分数等式试写预测.png"


def fit(rows):
    assert len(rows)==2
    keys=["②","25","after5","≤","50","after0"]
    bank=defaultdict(list);bottom=defaultdict(list);gaps=defaultdict(list);slopes=[];spans=[]
    for row in rows:
        assert tuple(k for k,_,_ in row)==UNITS
        info=readings(row)
        box=np.array(info["boxes"]);x=(box[:,0]+box[:,2])/2
        slope=float((box[4,3]-box[1,3])/(x[4]-x[1]));slopes.append(slope)
        dy=slope*(x-x[1]);dy[0]=0
        base=box[1,3];spans.append(info["width"])
        for i,(role,(_,a,b)) in enumerate(zip(keys,row)):
            bank[role].append(mask_data(a));bottom[role].append(round(float(b[3]-base-dy[i])))
        for key,gap in zip(["marker","after5","before_comparison","after_comparison","after0"],info["gaps"]):
            gaps[key].append(gap)
    gaps["%"]=gaps["after5"]+gaps["after0"]
    result=dict(training_rows=[1,2],training_count=12,photo_sha256=DIGEST,joined=["25","50"],
                bank=bank,bottom=bottom,gaps={k:gap_styles(v) for k,v in gaps.items()},
                measured_gaps=gaps,slope=float(np.median(slopes)),row_slopes=slopes,span=max(spans))
    save_json(LAB/"profile.json",result,keep=True)
    return result


def montage(original,adapted,actual):
    rows=[original,adapted,*actual];strips=[]
    for row in rows:
        raw,_=joint(row);im=image_for(raw)
        im=im.resize((round(im.width*2.1),round(im.height*2.1)),Image.Resampling.LANCZOS)
        info=readings(row)
        values=[info["marker_gap"],*info["digit_to_percent"],info["less_height"],info["width"]]
        strips.append((im,values,max(94,im.height+20)))
    top=151
    board=Image.new("RGB",(1310,top+sum(x[2] for x in strips)+75),"white")
    d=ImageDraw.Draw(board);ink="#24372d";green="#276047";muted="#51695b";rule="#d8e2d9"
    d.text((31,16),"百分数不等式的五遍亲笔",font=font(36),fill=ink)
    d.text((33,72),"各行按圈号对齐，保留字形、间距和倾斜。右侧单位为校正后的纸面像素。",font=font(19),fill=muted)
    columns=[827,936,1046,1140,1237]
    for x,h in zip(columns,["② 到 25","25 到 %","50 到 %","≤ 高","整行宽"]):
        d.text((x,124),h,font=font(21),fill=green,anchor="mm")
    labels=["收图前预测","校准后试写"]+["亲笔第"+n+"遍" for n in "一二三四五"]
    for i,(label,(im,values,step)) in enumerate(zip(labels,strips)):
        mid=top+step//2;d.line((31,top,1277,top),fill=rule,width=2 if i in (0,2,4) else 1)
        d.text((33,mid),label,font=font(22),fill=green if i<2 else ink,anchor="lm")
        board.paste(im,(184,mid-im.height//2))
        for x,v in zip(columns,values):d.text((x,mid),str(v).replace("-","−"),font=font(23),fill=ink,anchor="mm")
        top+=step
    d.text((33,top+18),"前两遍用于校准，后三遍用于检验。负间距表示数字和百分号的横向范围有重叠。",font=font(17),fill=muted)
    board.save(GRID)


def freeze_next():
    NEXT_DIR.mkdir(exist_ok=True)
    meta=NEXT_DIR/"prediction.json";full=NEXT_DIR/"full.png";coords=NEXT_DIR/"glyphs.npz"
    if meta.exists():
        rec=json.loads(meta.read_text(encoding="utf8"))
        assert rec["text"]==NEXT_TEXT and rec["seed"]==NEXT_SEED
        assert [sha(p) for p in (full,coords,NEXT_PREVIEW)]==[rec[k] for k in ("full","trace","close")]
        return rec
    marks=[];one_page(NEXT_TEXT,NEXT_SEED,full,trace=marks,revision=11,paper_name="operators")
    assert [c for c,_,_ in marks]==["②","50","%","=","25","%","+","25","%"]
    assert not np.array_equal(marks[4][1],marks[7][1]) and not np.array_equal(marks[5][1],marks[8][1])
    dump_trace(coords,marks);edit=crop_on_photo(full,marks,NEXT_PREVIEW)
    files=[ROOT/"extended_ink.py",ROOT/"generate_text.py",LAB/"profile.json",EXPRESSION_DIR/"profile.json",
           NUMBERED_SET_DIR/"profile.json",NUMBERED_SET_DIR/"markers.json",OPERATOR_DIR/"paper.json",
           SAMPLES,STUDY/"browser-bank.json",PAPER]
    (NEXT_DIR/"source").mkdir(exist_ok=True)
    for p in files[:2]:copyfile(p,NEXT_DIR/"source"/p.name)
    rec=dict(created=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
             text=NEXT_TEXT,seed=NEXT_SEED,full=sha(full),trace=sha(coords),close=sha(NEXT_PREVIEW),
             edit=edit,inputs={str(p.relative_to(ROOT)):sha(p) for p in files},
             protocol="Measure the leading 50%, both occurrences of 25%, and spacing around = and + before fitting.")
    save_json(meta,rec,keep=True)
    return rec


def main():
    old=verify_blind();raw=json.loads((LAB/"blind.json").read_text(encoding="utf8"))
    assert old["full"]==raw["full_sha256"] and sha(LAB/"observed.npz")==raw["trace_sha256"]
    rows=measured_rows();fit(rows[:2])
    original=group_prediction(load_trace(PERCENT_DIR/"glyphs.npz"))
    adapted=[];one_page(PERCENT_TEXT,PERCENT_SEED,PAGE,trace=adapted,revision=11,paper_name="operators")
    assert tuple(c for c,_,_ in adapted)==UNITS
    dump_trace(LAB/"adapted.npz",adapted);edit=crop_on_photo(PAGE,adapted,LAB/"adapted-close.png")
    pre,post=score(original,rows[2:]),score(adapted,rows[2:])
    result=dict(train=[1,2],held=[3,4,5],held_groups=18,held_gaps=15,photo=edit,
                before=pre,after=post,profile_sha256=sha(LAB/"profile.json"))
    save_score(LAB/"holdout.json",result)
    montage(original,adapted,rows)
    print("pre",pre["errors"],"post",post["errors"])
    print("after",post["pred"])
    rec=freeze_next();print("next",rec["created"],rec["full"])


if __name__=="__main__":main()
