"""Present the held-out comparison and save an unobserved expression on the user's second blank sheet."""
from datetime import datetime, timedelta, timezone
import json
import numpy as np
from PIL import Image, ImageDraw

from expression_extract import LAB, LINES, readings
from expression_measure import save_score, score, separate
from generate_text import one_page
from ink_samples import ROOT, image_for
from operator_present import NEXT, SEED, TEXT, predict
from operator_study import PAPER, save_json
from paper_render import OUT, projected_ink
from round2_figures import font
from round2_freeze import dump_trace, sha
from round3_score import joint, load_trace

GRID=OUT/"两道算式五遍亲笔与预测对照.png"
CALIBRATED=OUT/"两道算式校准后信纸试写.png"
TRANSFER=ROOT/"symbols"/"division-expression-blind"
TRANSFER_TEXT="8÷(2+2)=4÷2"
TRANSFER_SEED=2026113013
TRANSFER_DETAIL=OUT/"两次除法算式预测.png"


def montage(before,after,actual):
    specs=[("收图前预测",before),("校准后试写",after)]
    specs.extend((f"亲笔 · 第{'一二三四五'[n]}遍",[r[n] for r in actual]) for n in range(5))
    strips=[]
    for label,columns in specs:
        images=[]
        for row in columns:
            a,_=joint(row)
            im=image_for(a)
            images.append(im.resize((round(im.width*2.2),round(im.height*2.2)),Image.Resampling.LANCZOS))
        strips.append((label,images,max(im.height for im in images)+20))
    height=176+sum(h for _,_,h in strips)+62
    board=Image.new("RGB",(1260,height),"white")
    d=ImageDraw.Draw(board);green="#224c3e";ink="#20362e";muted="#51685b";rule="#d7e1da"
    d.text((35,22),"两道算式的五遍亲笔与预测",font=font(36),fill=ink)
    d.text((37,86),"按相同纸面比例放大。每行从第一笔对齐，保留原来的字距和倾斜。",font=font(19),fill=muted)
    starts=[215,650]
    for x,t in zip(starts,LINES):d.text((x,136),t,font=font(23),fill=green)
    top=176
    for n,(label,images,h) in enumerate(strips):
        y=top+h//2
        d.line((36,top,1224,top),fill=rule,width=2 if n in (2,4) else 1)
        d.text((40,y),label,font=font(21),fill=green if n<2 else ink,anchor="lm")
        for x,im in zip(starts,images):
            board.paste(im,(x,y-im.height//2))
        top+=h
    d.text((38,top+12),"两式各取前两遍校准。第三、第四、第五遍用于检验。",font=font(17),fill=muted)
    board.save(GRID)


def crop_on_photo(png,trace,dest):
    g=json.loads((LAB.parent/"operators-study"/"paper.json").read_text(encoding="utf8"))
    layer=np.zeros((g["uv_height"]+1,g["uv_width"]+1),np.float32)
    for _,a,(l,t,r,b) in trace:np.maximum(layer[t:b,l:r],a,out=layer[t:b,l:r])
    cover=projected_ink(layer,g)
    page=Image.open(png).convert("RGB")
    changes=np.any(np.asarray(page)!=np.asarray(Image.open(PAPER).convert("RGB")),axis=2)
    assert not np.any(changes & (cover==0))
    y,x=np.where(changes)
    rect=[int(x.min()-19),int(y.min()-14),int(x.max()+21),int(y.max()+17)]
    part=page.crop(rect)
    part.resize((part.width*2,part.height*2),Image.Resampling.LANCZOS).save(dest)
    return {"crop":rect,"changed_pixels":int(changes.sum()),"outside_ink":0}


def next_prediction():
    TRANSFER.mkdir(exist_ok=True)
    meta=TRANSFER/"prediction.json"; trace_file=TRANSFER/"glyphs.npz"; png=TRANSFER/"full.png"
    if meta.is_file():
        rec=json.loads(meta.read_text(encoding="utf8"))
        assert rec["text"]==TRANSFER_TEXT and rec["seed"]==TRANSFER_SEED
        for f,k in [(png,"full"),(trace_file,"trace"),(TRANSFER_DETAIL,"close")]:
            assert sha(f)==rec[k]
        return rec
    marks=[]
    one_page(TRANSFER_TEXT,TRANSFER_SEED,png,trace=marks,revision=7,paper_name="operators")
    assert "".join(v[0] for v in marks)==TRANSFER_TEXT
    dump_trace(trace_file,marks)
    edit=crop_on_photo(png,marks,TRANSFER_DETAIL)
    sources=[ROOT/"extended_ink.py",ROOT/"generate_text.py",LAB/"profile.json",
             LAB.parent/"operators-study"/"paper.json",PAPER]
    rec=dict(created=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
             text=TRANSFER_TEXT,seed=TRANSFER_SEED,full=sha(png),close=sha(TRANSFER_DETAIL),
             trace=sha(trace_file),edit=edit,inputs={str(f.relative_to(ROOT)):sha(f) for f in sources},
             protocol="Compare both division signs in their changed contexts, especially the gap before the opening parenthesis. Score before training on the new repetitions.")
    save_json(meta,rec,keep=True)
    return rec


def main():
    predict();obs=readings(); held=[r[2:] for r in obs];orig=load_trace(NEXT/"glyphs.npz")
    new=[]
    one_page(TEXT,SEED,CALIBRATED,revision=7,trace=new,paper_name="operators")
    dump_trace(LAB/"adapted.npz",new)
    edit=crop_on_photo(CALIBRATED,new,LAB/"adapted-close.png")
    before,after=score(orig,held),score(new,held)
    result=dict(used=[1,2],held=[3,4,5],symbols=54,intervals=48,operators=21,
                before=before,after=after,photo=edit,profile_sha256=sha(LAB/"profile.json"),
                scoring="Same sealed seed for before and after; same source sheet. No held repetitions in the shipped bank.")
    save_score(LAB/"holdout.json",result)
    montage(separate(orig),separate(new),obs)
    print("holdout",before["total"],after["total"])
    rec=next_prediction()
    print("transfer",rec["created"],rec["full"])

if __name__=="__main__":main()
