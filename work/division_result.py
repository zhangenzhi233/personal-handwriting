"""Fit division spacing on two repetitions and compare the same prediction on the remaining three."""
from datetime import datetime, timedelta, timezone
import json
from shutil import copyfile

import numpy as np
from PIL import Image, ImageDraw

from division_measure import LAB, SHA, check_frozen, rows_from_file
from expression_measure import layout, metrics, save_score
from expression_result import TRANSFER, TRANSFER_SEED, TRANSFER_TEXT, crop_on_photo
from extended_ink import division_positions, expression_roles, EXPRESSION_DIR, OPERATOR_DIR, SAMPLES
from generate_text import one_page
from ink_samples import ROOT, STUDY, image_for
from operator_study import PAPER, save_json
from paper_render import OUT
from round2_figures import font
from round2_freeze import dump_trace, sha
from round3_score import joint, load_trace

GRID=OUT/"两次除法五遍亲笔与预测对照.png"
PAGE=OUT/"两次除法校准后信纸试写.png"
SET_LAB=LAB.parent/"set-expression-blind"
SET_TEXT="A∪(A∩B)=A"
SET_PREVIEW=OUT/"集合算式试写预测.png"
SET_SEED=2026113016


def calibrate(training):
    assert len(training)==2
    positions=division_positions(expression_roles(list(TRANSFER_TEXT)))
    values={}
    for row in training:
        gaps=layout(row)["gaps"]
        for index,edge in positions.items():
            values.setdefault(edge,[]).append(gaps[index-1])
    def variants(samples):
        return np.floor(np.quantile(samples,[0,.5,1])+.5).astype(int).tolist()
    profile=dict(used_rows=[1,2],photo_sha256=SHA,samples=values,
                 gaps={edge:variants(v) for edge,v in values.items()},
                 scope="Both photographed divisions follow a digit. Pool each side across the two divisors. "
                       "The two inner-facing bracket edges are measured separately for parenthesized divisors.")
    save_json(LAB/"spacing.json",profile,keep=True)
    return profile


def montage(pred,after,actual):
    labels=["收图前预测","校准后试写","亲笔第一遍","亲笔第二遍","亲笔第三遍","亲笔第四遍","亲笔第五遍"]
    strips=[]
    for label,row in zip(labels,[pred,after,*actual]):
        a,_=joint(row)
        im=image_for(a)
        im=im.resize((round(im.width*2.35),round(im.height*2.35)),Image.Resampling.LANCZOS)
        d=layout(row)
        strips.append((label,im,max(86,im.height+16),[d["gaps"][1],d["gaps"][9],d["width"]]))
    top=139
    board=Image.new("RGB",(1170,top+sum(h for _,_,h,_ in strips)+66),"white")
    draw=ImageDraw.Draw(board); dark="#23392f";green="#285e48";muted="#586b61";rule="#d7e0da"
    draw.text((32,17),"两次除法的五遍实写",font=font(36),fill=dark)
    draw.text((33,68),"各行按第一个数字左对齐，放大比例相同。右侧按校正后的纸面像素计。",font=font(19),fill=muted)
    xs=(845,972,1095)
    for x,s in zip(xs,("÷ 到 (","÷ 到 2","整行宽")):
        draw.text((x,115),s,font=font(21),fill=green,anchor="mm")
    for i,(name,im,h,numbers) in enumerate(strips):
        y=top+h//2
        draw.line((32,top,1138,top),fill=rule,width=2 if i in (0,2,4) else 1)
        draw.text((35,y),name,font=font(22),fill=green if i<2 else dark,anchor="lm")
        board.paste(im,(193,y-im.height//2))
        for x,value in zip(xs,numbers):draw.text((x,y),str(value),font=font(23),fill=dark,anchor="mm")
        top+=h
    draw.text((32,top+13),"第一、二遍用于校准间距，第三至五遍用于检验。两行试写沿用同一组字形。",font=font(18),fill=muted)
    board.save(GRID)


def freeze_set():
    SET_LAB.mkdir(exist_ok=True)
    full=SET_LAB/"full.png"; trace=SET_LAB/"glyphs.npz"; manifest=SET_LAB/"prediction.json"
    if manifest.is_file():
        record=json.loads(manifest.read_text(encoding="utf8"))
        assert record["text"]==SET_TEXT and record["seed"]==SET_SEED
        for name,path in [("full",full),("trace",trace),("close",SET_PREVIEW)]:
            assert sha(path)==record[name]
        return record
    marks=[]
    one_page(SET_TEXT,SET_SEED,full,trace=marks,revision=8,paper_name="operators")
    assert "".join(v[0] for v in marks)==SET_TEXT
    old=json.loads(SAMPLES.read_text(encoding="utf8"))
    assert set(SET_TEXT)-set(old["bank"])=={"="}
    dump_trace(trace,marks)
    edit=crop_on_photo(full,marks,SET_PREVIEW)
    sources=[ROOT/"extended_ink.py",ROOT/"generate_text.py",SAMPLES,STUDY/"browser-bank.json",
             EXPRESSION_DIR/"profile.json",LAB/"spacing.json",OPERATOR_DIR/"operators.json",
             OPERATOR_DIR/"paper.json",PAPER]
    (SET_LAB/"source").mkdir(exist_ok=True)
    for path in sources[:2]:copyfile(path,SET_LAB/"source"/path.name)
    record=dict(created=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
                text=SET_TEXT,seed=SET_SEED,full=sha(full),trace=sha(trace),close=sha(SET_PREVIEW),edit=edit,
                inputs={str(path.relative_to(ROOT)):sha(path) for path in sources},
                protocol="Compare five naturally written rows with the saved line before fitting. Measure A variants, "
                         "the width and height of union/intersection relative to the letters, and their neighbouring gaps.")
    save_json(manifest,record,keep=True)
    return record


def main():
    frozen=check_frozen()
    initial=json.loads((LAB/"blind.json").read_text(encoding="utf8"))
    assert initial["original_sha256"]==frozen["full"] and initial["trace_sha256"]==sha(LAB/"observed.npz")
    rows=rows_from_file()
    profile=calibrate(rows[:2])
    predicted=load_trace(TRANSFER/"glyphs.npz"); updated=[]
    one_page(TRANSFER_TEXT,TRANSFER_SEED,PAGE,revision=8,trace=updated,paper_name="operators")
    assert all(c==s and np.array_equal(a,b) for (c,a,_),(s,b,_) in zip(predicted,updated))
    dump_trace(LAB/"adapted.npz",updated)
    photo=crop_on_photo(PAGE,updated,LAB/"adapted-close.png")
    before,after=[metrics(p,rows[2:]) for p in (predicted,updated)]
    for record in (before,after):
        trg=np.asarray([q["gaps"] for q in record["real"]])
        delta=np.abs(np.asarray(record["pred"]["gaps"])-trg)
        record["errors"]["division_four"]=float(np.mean(delta[:,[0,1,8,9]]))
        record["errors"]["inside_brackets"]=float(np.mean(delta[:,[2,5]]))
    # The frozen transfer and the evaluation render use exactly the same 11 ink masks.
    result=dict(used=[1,2],held=[3,4,5],positions_per_line=11,gaps_per_line=10,
                before=before,after=after,photo=photo,profile_sha256=sha(LAB/"spacing.json"))
    save_score(LAB/"holdout.json",result)
    montage(predicted,updated,rows)
    print("spacing",profile["gaps"],"full widths",before["pred"]["width"],after["pred"]["width"])
    print("held errors",before["errors"],after["errors"])
    rec=freeze_set()
    print("next",rec["created"],rec["text"],rec["full"])


if __name__=="__main__":main()
