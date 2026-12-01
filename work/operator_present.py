"""Show the measured rows and seal predictions for two new arithmetic expressions."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from generate_text import one_page
from ink_samples import ROOT, image_for
from operator_study import FROZEN, LAB, PAPER, SIGNS, save_json
from paper_render import OUT, projected_ink
from round2_figures import font
from round2_freeze import dump_trace, sha
from round3_score import load_trace

TEXT="3×4≠3+4\n(8±2)÷2=4±1"
SEED=2026113010
NEXT=ROOT/"symbols"/"expressions-blind"
FULL=OUT/"两道算式信纸预测.png"
DETAIL=OUT/"两道算式预测局部.png"
GRID=OUT/"六种运算符五遍亲笔对照.png"


def draw_mask(board,mask,center,scale):
    im=image_for(mask).resize((round(mask.shape[1]*scale),round(mask.shape[0]*scale)),Image.Resampling.BICUBIC)
    board.paste(im,(round(center[0]-im.width/2),round(center[1]-im.height/2)))


def comparisons():
    board=Image.new("RGB",(1080,690),"white")
    draw=ImageDraw.Draw(board);dark="#17382e";soft="#52655c";line="#cfdbd4"
    draw.text((36,23),"六种运算符的五遍亲笔",font=font(34),fill=dark)
    draw.text((38,80),"同一纸面比例放大。每行左起两个亲笔样本用于校准，后三个用于检验。",font=font(18),fill=soft)
    xs=[185,339,493,648,804,961]
    for x,word in zip([64]+xs,["符号","原预测","第一遍","第二遍","第三遍","第四遍","第五遍"]):
        draw.text((x,139),word,font=font(18),fill=dark,anchor="mm")
    src=load_trace(LAB/"observed.npz");pred=load_trace(FROZEN/"glyphs.npz")
    for j,ch in enumerate(SIGNS):
        y=198+j*78
        draw.line((35,y-39,1040,y-39),fill=line)
        draw.text((65,y),ch,font=font(29),fill=dark,anchor="mm")
        for x,(_,mask,_) in zip(xs,[pred[j]]+src[j*5:j*5+5]):
            draw_mask(board,mask,(x,y),2.1)
    draw.line((567,128,567,630),fill="#779987",width=2)
    draw.text((38,649),"原预测保留了收图时的版本。墨迹来自你的照片，页面标签用印刷字标注。",font=font(16),fill=soft)
    board.save(GRID)


def predict():
    NEXT.mkdir(exist_ok=True)
    manifest=NEXT/"prediction.json"
    if manifest.is_file():
        fixed=json.loads(manifest.read_text(encoding="utf8"))
        assert fixed["text"]==TEXT and fixed["seed"]==SEED
        for file,k in [(FULL,"full"),(DETAIL,"close"),(NEXT/"glyphs.npz","trace")]:
            assert sha(file)==fixed[k],file
        for name,digest in fixed["inputs"].items():
            copies=(ROOT/name,NEXT/"source"/name)
            assert any(p.is_file() and sha(p)==digest for p in copies),name
        return fixed
    trace=[]
    one_page(TEXT,SEED,FULL,revision=6,paper_name="operators",trace=trace)
    assert "".join(x[0] for x in trace)==TEXT.replace("\n","")
    dump_trace(NEXT/"glyphs.npz",trace)
    g=json.loads((LAB/"paper.json").read_text(encoding="utf8"))
    flat=np.zeros((g["uv_height"]+1,g["uv_width"]+1),np.float32)
    for _,a,(l,t,r,b) in trace:np.maximum(flat[t:b,l:r],a,out=flat[t:b,l:r])
    mask=projected_ink(flat,g)
    im=Image.open(FULL).convert("RGB")
    diff=(np.array(im)!=np.array(Image.open(PAPER).convert("RGB"))).any(axis=2)
    outside=int(np.count_nonzero(diff&(mask==0)))
    assert outside==0 and diff.sum()>1500
    yy,xx=np.where(diff)
    rect=(int(xx.min()-19),int(yy.min()-16),int(xx.max()+21),int(yy.max()+18))
    im.crop(rect).resize(((rect[2]-rect[0])*2,(rect[3]-rect[1])*2),Image.Resampling.LANCZOS).save(DETAIL)
    base=ROOT/"symbols"
    record=dict(created=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
                text=TEXT,seed=SEED,revision=6,paper="operators",full=sha(FULL),close=sha(DETAIL),
                trace=sha(NEXT/"glyphs.npz"),photo_sha256=sha(PAPER),crop=rect,
                changed_pixels=int(diff.sum()),changed_outside_ink=outside,
                inputs={str(p.relative_to(ROOT)):sha(p) for p in
                        [ROOT/"generate_text.py",ROOT/"extended_ink.py",LAB/"operators.json",LAB/"context.json",
                         LAB/"paper.json",ROOT/"study"/"browser-bank.json",base/"old-samples.json"]},
                protocol="Score same-expression handwriting before fitting. Measure both side gaps and operator height relative to digits. Evaluate the two occurrences of ± separately.")
    save_json(manifest,record,keep=True)
    return record


if __name__=="__main__":
    comparisons()
    rec=predict()
    print(rec["text"],rec["created"],rec["crop"],rec["changed_pixels"],rec["full"])
