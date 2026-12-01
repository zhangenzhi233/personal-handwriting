"""Fit two handwritten probability rows, retain three for evaluation, and seal the swapped prompt."""
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import json
from shutil import copyfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from expression_measure import save_score
from expression_result import crop_on_photo
from extended_ink import DIVISION_DIR, EXPRESSION_DIR, NUMBERED_SET_DIR, OPERATOR_DIR, PERCENT_STUDY, SET_DIR, SUM_STUDY, SAMPLES
from generate_text import PROFILE, ROUND3_PROFILE, one_page
from ink_samples import ROOT, STUDY, image_for
from operator_study import PAPER, save_json
from optical_spacing import RULES
from paper_render import OUT, mask_data
from probability_measure import ACTUAL_TEXT, BLIND, DIGEST, LAB, PHOTO, PROMPT, SEED, UNITS, readings, score, verify_prior
from round2_figures import font
from round2_freeze import dump_trace, sha
from round3_score import joint, load_trace
from set_measure import observed_rows
from set_result import gap_styles

GRID=OUT/"概率式五遍亲笔与预测对照.png"
PAGE=OUT/"概率式留白校准后信纸试写.png"
NEXT_TEXT="P(B)=25%，P(A)=50%"
NEXT_SEED=2026113031
NEXT_DIR=LAB.parent/"reversed-probability-blind"
NEXT_PREVIEW=OUT/"概率式换序与逗号试写预测.png"


def fit(rows,*,directory=LAB,photo_sha=DIGEST,contact="row 2 left suffix: lower equals and 5 reach one another; combined ink preserved"):
    assert len(rows)==2
    bank=defaultdict(list);bottom=defaultdict(list);parts=defaultdict(list);gaps=defaultdict(list);right_offsets=[]
    for row in rows:
        info=readings(row);boxes=info["boxes"]
        assert not info["comma"]
        gaps["between"].append(info["between"]);right_offsets.append(info["relative_right_base"])
        for start in (0,4):
            word,ink,box=row[start];baseline=boxes[start+2][3];suffix="="+row[start+2][0]+"%"
            bank[word].append(mask_data(ink));bottom[word].append(box[3]-baseline)
            gaps[word].append(info["gaps"][start])
            cluster=row[start+1:start+4];combined,_=joint(cluster)
            l=min(b[0] for _,_,b in cluster);t=min(b[1] for _,_,b in cluster)
            bank[suffix].append(mask_data(combined));bottom[suffix].append(t+combined.shape[0]-baseline)
            parts[suffix].append([dict(c=c,x=b[0]-l,y=b[1]-t,png=mask_data(a)) for c,a,b in cluster])
    result=dict(training_rows=[1,2],training_count=16,photo_sha256=photo_sha,bank=bank,bottom=bottom,parts=parts,
                measured_gaps=gaps,gaps={k:gap_styles(v) for k,v in gaps.items()},right_offset=gap_styles(right_offsets),
                measured_right_offset=right_offsets,measured_separator="single whitespace",
                contact=contact)
    save_json(directory/"profile.json",result,keep=True)


def montage(original,control,calibrated,actual,*,output=GRID,title="五遍概率式的字形与留白"):
    labels=["动笔前预测（逗号）","旧版试写（空格）","校准后试写（空格）",*["亲笔第"+n+"遍" for n in "一二三四五"]]
    strips=[]
    for row in (original,control,calibrated,*actual):
        a,_=joint(row);im=image_for(a);im=im.resize((im.width*2,im.height*2),Image.Resampling.LANCZOS)
        m=readings(row);strips.append((im,[m["between"],*m["notation_width"],m["width"]],max(94,im.height+19)))
    top=143;board=Image.new("RGB",(1440,top+sum(s[2] for s in strips)+91),"white")
    d=ImageDraw.Draw(board);ink="#253b30";green="#295d46";muted="#52685b";cols=(980,1111,1239,1361)
    d.text((31,14),title,font=font(35),fill=ink)
    d.text((32,68),"各行按开头的 P 对齐，保留同一比例。右侧单位为透视校正后的纸面像素。",font=font(19),fill=muted)
    for x,head in zip(cols,("两式间隔",actual[0][0][0]+" 宽",actual[0][4][0]+" 宽","整行宽")):
        d.text((x,119),head,font=font(20),fill=green,anchor="mm")
    for i,(label,(im,values,step)) in enumerate(zip(labels,strips)):
        mid=top+step//2;d.line((30,top,1407,top),fill="#d9e4dc",width=2 if i in (0,3,5) else 1)
        d.text((31,mid),label,font=font(20),fill=green if i<3 else ink,anchor="lm")
        board.paste(im,(235,mid-im.height//2))
        for x,v in zip(cols,values):d.text((x,mid),str(v),font=font(23),fill=ink,anchor="mm")
        top+=step
    d.text((32,top+12),"两式间隔从第一个 % 的右边缘量到第二个 P 的左边缘。第一行的间隔包含逗号。",font=font(18),fill=muted)
    d.text((32,top+42),"校准仅用了亲笔前两遍，后三遍独立检验。旧版空格行与动笔前预测使用同一版程序及同一个随机种子。",font=font(17),fill=muted)
    board.save(output)


def freeze_next():
    NEXT_DIR.mkdir(exist_ok=True)
    meta=NEXT_DIR/"prediction.json";full=NEXT_DIR/"full.png";coords=NEXT_DIR/"glyphs.npz"
    if meta.is_file():
        rec=json.loads(meta.read_text(encoding="utf8"))
        assert rec["text"]==NEXT_TEXT and rec["seed"]==NEXT_SEED
        assert [sha(p) for p in (full,coords,NEXT_PREVIEW)]==[rec[k] for k in ("full","trace","close")]
        return rec
    marks=[];one_page(NEXT_TEXT,NEXT_SEED,full,trace=marks,revision=13,paper_name="operators")
    assert [c for c,_,_ in marks]==["P(B)","=","25","%","，","P(A)","=","50","%"]
    dump_trace(coords,marks);edit=crop_on_photo(full,marks,NEXT_PREVIEW)
    code=[ROOT/(name+".py") for name in ("extended_ink","generate_text","paper_render","optical_spacing","experiment","ink_samples")]
    files=code+[LAB/"profile.json",PHOTO,PROFILE,ROUND3_PROFILE,RULES,ROOT/"round5"/"layout.json",
                SAMPLES,SAMPLES.with_name("constructed.json"),OPERATOR_DIR/"operators.json",OPERATOR_DIR/"paper.json",
                EXPRESSION_DIR/"profile.json",DIVISION_DIR/"spacing.json",SET_DIR/"profile.json",NUMBERED_SET_DIR/"profile.json",
                NUMBERED_SET_DIR/"markers.json",PERCENT_STUDY/"profile.json",SUM_STUDY/"profile.json",SUM_STUDY/"notations.json",
                STUDY/"browser-bank.json",PAPER]
    sources=NEXT_DIR/"source";sources.mkdir(exist_ok=True)
    for p in code:copyfile(p,sources/p.name)
    rec=dict(created=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
             text=NEXT_TEXT,seed=NEXT_SEED,full=sha(full),trace=sha(coords),close=sha(NEXT_PREVIEW),edit=edit,
             inputs={str(p.relative_to(ROOT)):sha(p) for p in files},
             protocol="Check presence of a comma before splitting it; measure clause widths, equals centers, and spacing after reversing clause order.")
    save_json(meta,rec,keep=True);return rec


def main():
    cv2.setNumThreads(2);prior=verify_prior();blind=json.loads((LAB/"blind.json").read_text(encoding="utf8"))
    assert prior["full"]==blind["original"] and sha(LAB/"observed.npz")==blind["observed"]
    rows=observed_rows(LAB,UNITS);fit(rows[:2])
    original=load_trace(BLIND/"glyphs.npz");control=load_trace(LAB/"control.npz")
    calibrated=[];one_page(ACTUAL_TEXT,SEED,PAGE,trace=calibrated,revision=13,paper_name="operators")
    assert tuple(c for c,_,_ in calibrated)==UNITS
    dump_trace(LAB/"adapted.npz",calibrated);edit=crop_on_photo(PAGE,calibrated,LAB/"adapted-close.png")
    checks={k:score(row,rows[2:]) for k,row in (("sealed",original),("control",control),("after",calibrated))}
    same_text=[];full=LAB/"explicit-comma.png";one_page(PROMPT,SEED,full,trace=same_text,revision=13,paper_name="operators")
    assert [c for c,_,_ in same_text]==[c for c,_,_ in original] and readings(same_text)["comma"]
    dump_trace(LAB/"explicit-comma.npz",same_text);comma_edit=crop_on_photo(full,same_text,LAB/"explicit-comma-close.png")
    save_score(LAB/"holdout.json",dict(train=[1,2],held=[3,4,5],held_groups=24,held_inside_gaps=18,
        held_separators=3,photo=edit,explicit_comma=comma_edit,profile_sha256=sha(LAB/"profile.json"),**checks))
    montage(original,control,calibrated,rows)
    for k,z in checks.items():print(k,z["errors"])
    print("new",checks["after"]["pred"]["between"],checks["after"]["pred"]["axes"],checks["after"]["pred"]["width"])
    record=freeze_next();print("next",record["created"],record["full"])


if __name__=="__main__":main()
