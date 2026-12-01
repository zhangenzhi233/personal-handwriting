"""Publish the held-out Chinese comparison and seal a new sentence for transfer."""
from datetime import datetime, timedelta, timezone
import json
from shutil import copyfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from expression_measure import save_score
from generate_text import one_page
from ink_samples import ROOT, image_for
from operator_study import save_json
from paper_render import OUT
from round2_figures import assemble, font, paste_ink
from round2_freeze import dump_trace, sha
from round3_score import load_trace
from round6_extract import FROZEN, LAB, verify_seal
from round6_measure import GROUPS, layout, natural, on_paper, real_rows, score
from round6_prediction import SEED, TEXT, UNSAMPLED

GRID=OUT/"桥边与信号灯五遍亲笔与预测对照.png"
GLYPHS=OUT/"六个新字与五遍亲笔对照.png"
PAGE=OUT/"桥边与信号灯校准后信纸试写.png"
NEXT="前方有座桥，桥边有信号灯"
NEXT_SEED=2026113007
NEXT_DIR=ROOT/"round7-blind"
NEXT_PREVIEW=OUT/"前方有座桥试写预测.png"


def figures(before,after,real):
    entries=[("动笔前预测",before),("校准后试写",after),*[("亲笔第"+n+"遍",row) for n,row in zip("一二三四五",real)]]
    sizes=[(name,row,max(94,round(assemble(row).shape[0]*1.58)+15)) for name,row in entries]
    board=Image.new("RGB",(1200,134+sum(h for _,_,h in sizes)+68),"white")
    ink="#213b32";green="#295f49";muted="#52685e";rule="#d0dfd6"
    d=ImageDraw.Draw(board)
    d.text((28,14),TEXT,font=font(33),fill=ink)
    d.text((30,66),"各行按「小」对齐，字形、字距和高低保留同一纸面比例。",font=font(18),fill=muted)
    for x,title in zip((865,1002,1135),("整行宽","「边」宽","后半句抬高")):
        d.text((x,112),title,font=font(18),fill=green,anchor="mm")
    top=134
    for i,(name,row,step) in enumerate(sizes):
        m=layout(row);mid=top+step//2
        d.line((28,top,1170,top),fill=rule,width=2 if i in (0,2,4) else 1)
        d.text((30,mid),name,font=font(20),fill=green if i<2 else ink,anchor="lm")
        paste_ink(board,assemble(row),179,mid,1.58)
        for x,v in zip((865,1002,1135),(m["width"],m["glyph_width"][TEXT.index("边")],m["lift"])):
            d.text((x,mid),f"{v:g}",font=font(22),fill=ink,anchor="mm")
        top+=step
    d.text((29,top+6),"数值单位为纸面像素。抬高量取逗号两侧各六个汉字底缘的中位数之差。",font=font(16),fill=muted)
    d.text((29,top+33),"前两遍用于校准，后三遍独立检验。第四遍的「小车」按相连的原笔迹展示。",font=font(16),fill=muted)
    board.save(GRID)
    board=Image.new("RGB",(929,666),"white");d=ImageDraw.Draw(board)
    d.text((24,12),"六个原先靠推断的字",font=font(30),fill=ink)
    d.text((24,63),"同一倍数放大，保留横竖比例和各字占宽。",font=font(17),fill=muted)
    centers=[221+126*j for j in range(6)]
    for x,c in zip(centers,UNSAMPLED):d.text((x,111),c,font=font(23),fill=green,anchor="mm")
    for n,(label,row) in enumerate(entries):
        y=139+n*74
        d.line((23,y,902,y),fill=rule,width=2 if n in (0,2,4) else 1)
        d.text((25,y+36),label,font=font(17),fill=ink,anchor="lm")
        for x,i in zip(centers,GROUPS["inferred"]):
            a=row[i][1];thumb=image_for(a,1.1)
            thumb=thumb.resize((round(thumb.width*1.62),round(thumb.height*1.62)),Image.Resampling.LANCZOS)
            board.paste(thumb,(x-thumb.width//2,y+36-thumb.height//2))
    board.save(GLYPHS)


def adapt():
    cv2.setNumThreads(2)
    manifest,before=verify_seal();rows=real_rows()
    blind=json.loads((LAB/"blind.json").read_text(encoding="utf8"))
    assert sha(LAB/"observed.npz")==blind["observed"] and manifest["image_sha256"]==blind["seal"]
    assert sha(LAB/"v14-control.png")==blind["seal"] and sha(LAB/"v14-control.npz")==manifest["trace_sha256"]
    marks=[];one_page(TEXT,SEED,PAGE,trace=marks,revision=15)
    assert "".join(c for c,_,_ in marks)==TEXT
    dump_trace(LAB/"adapted.npz",marks)
    edit=on_paper(marks,PAGE,LAB/"adapted-close.png")
    held=list(enumerate(rows))[2:]
    results=dict(train=[1,2],held=[3,4,5],profile=sha(LAB/"profile.json"),blind=sha(LAB/"blind.json"),
                 before=score(before,held),after=score(marks,held),human=natural(held),paper=edit)
    save_score(LAB/"holdout.json",results)
    for key in ("before","after"):
        q=results[key];print(key,q["shape"],"centers",q["centers"],"gaps",q["gaps"],"width",q["layout"]["width"],"lift",q["layout"]["lift"])
    print("human",results["human"])
    figures(before,marks,rows)


def freeze_next():
    NEXT_DIR.mkdir(exist_ok=True)
    metadata=NEXT_DIR/"prediction.json";page=NEXT_DIR/"prediction.png";coords=NEXT_DIR/"glyphs.npz";bank=NEXT_DIR/"inferred.json"
    files={"page":page,"trace":coords,"preview":NEXT_PREVIEW,"inferred":bank}
    if metadata.exists():
        m=json.loads(metadata.read_text(encoding="utf8"))
        assert m["text"]==NEXT and m["seed"]==NEXT_SEED
        assert all(sha(p)==m["hashes"][k] for k,p in files.items())
        return m
    row=[];one_page(NEXT,NEXT_SEED,page,trace=row,export_missing=bank,revision=15)
    assert "".join(c for c,_,_ in row)==NEXT
    assert list(json.loads(bank.read_text(encoding="utf8")))==["座"]
    for repeated in ("桥","有"):
        variants=[a for c,a,_ in row if c==repeated]
        assert len(variants)==2 and not np.array_equal(*variants)
    dump_trace(coords,row);edit=on_paper(row,page,NEXT_PREVIEW)
    prior=json.loads((FROZEN/"prediction.json").read_text(encoding="utf8"))["input_sha256"]
    symbols=json.loads((ROOT/"symbols/reversed-probability-blind/prediction.json").read_text(encoding="utf8"))["inputs"]
    inputs=set(prior)|set(symbols)|{"round6/profile.json","round6/recent-refs.npz","symbols/reversed-probability-study/profile.json"}
    hashes={s:sha(ROOT/s) for s in sorted(inputs)}
    backup=NEXT_DIR/"source";backup.mkdir(exist_ok=True)
    for path in hashes:
        if path.endswith(".py"):
            dest=backup/path;dest.parent.mkdir(parents=True,exist_ok=True);copyfile(ROOT/path,dest)
    m={"created":datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
       "text":NEXT,"seed":NEXT_SEED,"revision":15,"inferred_chars":["座"],"observed_han_from_round6":list(UNSAMPLED),
       "hashes":{k:sha(p) for k,p in files.items()},"inputs":hashes,"photo":edit,
       "protocol":"Compare both occurrences of 桥 and 有, the previously unseen 座, the comma spacing and total width with five repetitions before fitting the first two."}
    save_json(metadata,m,keep=True)
    return m


def html(url):
    blind=json.loads((LAB/"blind.json").read_text(encoding="utf8"))
    held=json.loads((LAB/"holdout.json").read_text(encoding="utf8"))
    before,after=held["before"],held["after"];human=held["human"]
    group_rows=[]
    for key,name in (("inferred","原先由模型推断的六个字"),("sampled","原来已有亲笔的六个字")):
        group_rows.append(f'<tr><td>{name}</td><td>{after["shape"][key]["n"]}</td><td>{before["shape"][key]["mean"]:.2f}%</td><td>{after["shape"][key]["mean"]:.2f}%</td><td>{human["shape"][key]["mean"]:.2f}%</td></tr>')
    return f"""<section class="area" id="newglyphs"><h2>小车停在桥边，前方有信号灯</h2>
<figure class="compact"><img class="detail" src="{url(LAB/'adapted-close.png')}" alt="用前两遍校准后，在实拍信纸上写出的这句话"></figure>
<p>这句里原先靠模型推断的六个字是桥、边、方、有、信、号。前两遍为每个字提供了两种亲笔写法。原预测的「边」宽 55 个纸面像素，五遍亲笔分别宽 28、28、33、30、28 像素。</p>
<p>在留出的后三遍上，六个新字的平均轮廓偏差从字高的 {before["shape"]["inferred"]["mean"]:.2f}% 降到 {after["shape"]["inferred"]["mean"]:.2f}%。同三个样本彼此比较为 {human["shape"]["inferred"]["mean"]:.2f}%。可分清边界的 29 处相邻字中心距，平均误差从 {before["centers"]["mean"]:.2f} 降到 {after["centers"]["mean"]:.2f} 个纸面像素。</p>
<p>新版整行宽 {after["layout"]["width"]} 像素，后三遍亲笔为 383、383、381。逗号后半句抬高了 {after["layout"]["lift"]:g} 像素，后三遍实写抬高 22、23.5、24，仍比这次试写更明显。</p>
<div class="controls"><button id="try-bridge" type="button" disabled>在信纸上试写这句中文</button></div>
<details class="compact"><summary>看逐字放大、五遍间距和原预测</summary>
<figure><img class="wide" src="{url(GRID)}" alt="同一比例的原预测、校准后试写与五遍亲笔"></figure>
<figure><img class="wide" src="{url(GLYPHS)}" alt="桥、边、方、有、信、号逐字比较，保留各自笔画比例"></figure>
<figure><img class="detail" src="{url(FROZEN/'preview.png')}" alt="动笔前已保存的原预测"></figure>
<div class="tbl"><table><thead><tr><th>字形来源</th><th>检验字次</th><th>原预测</th><th>校准后</th><th>亲笔彼此比较</th></tr></thead><tbody>{"".join(group_rows)}</tbody></table></div>
<p>各字先等比缩到相同高度，再量两边轮廓的平均距离。第四遍「小」和「车」横向相接，第二至五遍「停」的笔画在相邻行之间难以划清。这些位置保留在整行图中，单字轮廓和涉及它们的字距另行排除。五遍中的逗号都清晰可见。</p>
<img class="wide" src="{url(LAB/'native-lines.png')}" alt="用户照片转正后的五遍亲笔局部"></details></section>
<section class="area" id="next-chinese"><h2>动笔前保存的「{NEXT}」</h2>
<img class="detail" src="{url(NEXT_PREVIEW)}" alt="前方有座桥，桥边有信号灯的动笔前预测">
<p>这张历史预测中，「座」由模型推断，两个「桥」和两个「有」取自当时已有的亲笔样本。本页的五遍对照记录了后来实写的结果。</p>
<div class="controls"><button id="try-bridge-next" type="button" disabled>用现有字样试写这句</button></div></section>"""


if __name__=="__main__":
    adapt()
    record=freeze_next();print("next",record["created"],record["hashes"]["page"])
