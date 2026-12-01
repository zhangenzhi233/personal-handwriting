"""Compare the sealed star sentence and freeze a new sentence on photographed paper."""
from datetime import datetime, timedelta, timezone
from shutil import copyfile

import numpy as np
from PIL import Image, ImageDraw

from generate_text import current_profile, load_assets, one_page
from handwriting_context import ruled_form
from paper_render import OUT, mask_data, projected_ink
from review_pages import normalize
from round2_figures import font
from round2_freeze import dump_trace
from round8_study import (LAB, OBSERVED, OLD, PAD, PITCH, PROMPT, ROOT, SEAL, load_trace,
                          read, save_json, score, sealed, sha)

NEXT="朋友抬头看星星，我也看了看。"
SEED=2026113009
FREEZE=ROOT/"round9-blind"
PAGE=OUT/"朋友抬头看星星横线信纸试写.png"
PREVIEW=OUT/"朋友抬头看星星试写局部.png"
FIGURE=OUT/"窗边看星星五遍亲笔与预测对照.png"


def comparison(m, row):
    study=read(LAB/"blind.json")
    assert sha(SEAL/"prediction.png")==study["predicted_sha256"]==m["paper_sha256"]
    assert [sha(LAB/f"observed-{n}.npz") for n in range(1,6)]==study["measured_trace"]
    data=[load_trace(LAB/f"observed-{n}.npz") for n in range(1,6)]
    record=dict(blind=sha(LAB/"blind.json"),profile=sha(LAB/"profile.json"),
                train=[1,2],holdout=[3,4,5],before=study["held"],after=score(row,data,(3,4,5)),
                human_outline=study["human_outline"],human_count=study["human_comparisons"],
                adopted="Use local glyph forms and adjacent gaps when a measured pair recurs on ruled paper.",
                limitation="Widths from two shorter training lines underestimate the three holdout spans.")
    save_json(LAB/"validation.json",record,keep=True)
    return record


def grid(study,val):
    geom=read(ROOT/"round7"/"blank-geometry.json")
    photo=Image.open(LAB/"registered-photo.png")
    rendered=[Image.fromarray(normalize(Image.open(p).convert("RGB"),geom))
              for p in (SEAL/"prediction.png", LAB/"calibrated.png")]
    rows=[]
    for label,metrics,im in zip(("动笔前预测","前两遍校准后"),
                                (val["before"]["prediction"],val["after"]["prediction"]),rendered):
        rows.append((label,metrics,im,metrics["boxes"][0][0],PITCH))
    for i,metrics in enumerate(study["actual"],1):
        rows.append((f"亲笔第{'一二三四五'[i-1]}遍",metrics,photo,metrics["boxes"][0][0]+PAD,i*PITCH-17))
    board=Image.new("RGB",(1180,806),"#fafaf7")
    d=ImageDraw.Draw(board);ink="#1e3732";soft="#4d665e";border="#cdd7cf"
    d.text((30,20),"我和朋友坐在窗边，抬头看星星。",font=font(32),fill=ink)
    d.text((31,72),"同一纸面比例，按「我」左边缘和所在蓝线对齐。前两遍用于校准，后三遍用于检验。",font=font(18),fill=soft)
    d.text((974,119),"到末个星的宽度",font=font(17),anchor="mm",fill=soft)
    d.text((1111,119),"星间净距",font=font(17),anchor="mm",fill=soft)
    for j,(label,metrics,im,left,base) in enumerate(rows):
        y=134+j*80
        d.line((30,y,1148,y),fill=border,width=2 if j in (0,2,4) else 1)
        d.text((30,y+41),label,anchor="lm",font=font(19),fill=ink)
        patch=im.crop((left-8,base-47,left-8+537,base+9)).resize((730,76),Image.Resampling.LANCZOS)
        board.paste(patch,(169,y+2))
        for x,num in ((974,metrics["width"]),(1111,metrics["gaps"][-1])):
            d.text((x,y+40),str(num).replace("-","−"),font=font(24),anchor="mm",fill=ink)
    d.text((30,712),"宽度从「我」量到第二个「星」，单位为校正透视后的纸面像素。原预测的句号保留在图中。",font=font(17),fill=soft)
    d.text((30,746),"星间净距按墨迹左右边缘计算。第一遍的 −1 表示两字在横向投影上重叠 1 像素。",font=font(17),fill=soft)
    board.save(FIGURE)


def source_of(row,text=NEXT,revision=17,inferred=None):
    p=current_profile(revision);trial=p["ruled_context"];book=p["review"];bank=load_assets(p)["bank"]
    accepted={q["id"] for q in book["sources"]}
    review_ids={(q["c"],q["png"]):q["id"] for q in read(ROOT/"round7"/"review-candidates.json") if q["id"] in accepted}
    review_ids.update({(c,f["png"]):f["source"]["id"] for c,f in p.get("review_fixes",{}).items()})
    found=[]
    for i,(c,a,_) in enumerate(row):
        key=ruled_form(text,i,trial);png=mask_data(a)
        if key:
            q=trial["forms"][key];pick=q["bank"].index(png)
            entry=q["sources"][pick]
            found.append(dict(c=c,source=f"round{entry.get('round',8)}",**entry))
        elif c in book["bank"]:
            assert png in book["bank"][c]
            found.append(dict(c=c,source="review",id=review_ids[(c,png)]))
        elif inferred and c in inferred:
            found.append(dict(c=c,source="SDT",index=inferred[c].index(png)))
        elif c in p.get("measured_han",{}):
            q=p["measured_han"][c]
            entry=q["sources"][q["bank"].index(png)]
            found.append(dict(c=c,source=f"round{entry['round']}",**entry))
        else:
            found.append(dict(c=c,source="earlier-handwriting",index=bank[c].index(png)))
    return found


def verify_freeze():
    rec=read(FREEZE/"prediction.json")
    assert rec["text"]==NEXT and rec["seed"]==SEED
    for p,key in [(PAGE,"page"),(FREEZE/"prediction.png","page"),(PREVIEW,"preview"),
                  (FREEZE/"preview.png","preview"),(FREEZE/"glyphs.npz","trace"),
                  (OLD/"review-blank.jpg","blank"),(FREEZE/"inputs.json","inputs")]:
        assert sha(p)==rec["sha256"][key],p
    for rel,digest in read(FREEZE/"inputs.json").items():
        assert any(p.is_file() and sha(p)==digest for p in (FREEZE/"source"/rel,ROOT/rel)),rel
    return rec


def paper_preview(page_path, preview_path, row):
    geom=read(ROOT/"round7"/"blank-geometry.json")
    blank=Image.open(OLD/"review-blank.jpg").convert("RGB")
    page=Image.open(page_path).convert("RGB")
    layer=np.zeros((geom["uv_height"]+1,geom["uv_width"]+1),"f")
    for _,a,(x,y,r,b) in row:
        region=layer[y:b,x:r];np.maximum(region,a,out=region)
    coverage=projected_ink(layer,geom)
    changed=np.any(np.array(blank)!=np.array(page),axis=2)
    assert changed.sum()>1800 and not np.any(changed & (coverage==0))
    y,x=np.where(changed)
    crop=page.crop((int(x.min())-18,int(y.min())-15,int(x.max())+20,int(y.max())+18))
    crop.resize((2*crop.width,2*crop.height),Image.Resampling.LANCZOS).save(preview_path)
    return int(changed.sum())


def next_sentence():
    if (FREEZE/"prediction.json").exists():
        return verify_freeze()
    FREEZE.mkdir(exist_ok=True)
    paths=sorted(set(read(SEAL/"inputs.json"))|{"round8/profile.json"})
    hashes={}
    for name in paths:
        src=ROOT/name
        hashes[name]=sha(src)
        if name.endswith(".py") or name.startswith(("round7/","round8/")):
            dest=FREEZE/"source"/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            copyfile(src,dest)
    save_json(FREEZE/"inputs.json",hashes,keep=True)
    row=[]
    one_page(NEXT,SEED,PAGE,revision=17,paper_name="ruled",trace=row)
    assert "".join(x[0] for x in row)==NEXT
    sources=source_of(row)
    for c in ("星","看"):
        forms=[mask_data(a) for t,a,_ in row if t==c]
        assert len(set(forms))==len(forms)
    changed=paper_preview(PAGE,PREVIEW,row)
    copyfile(PAGE,FREEZE/"prediction.png");copyfile(PREVIEW,FREEZE/"preview.png")
    dump_trace(FREEZE/"glyphs.npz",row)
    hashes={key:sha(path) for key,path in (("page",PAGE),("preview",PREVIEW),("trace",FREEZE/"glyphs.npz"),
                 ("inputs",FREEZE/"inputs.json"),("blank",OLD/"review-blank.jpg"))}
    record=dict(text=NEXT,seed=SEED,revision=17,paper="ruled",sha256=hashes,sources=sources,
                changed=changed,outside=0,created=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"))
    save_json(FREEZE/"prediction.json",record,keep=True)
    return verify_freeze()


def html(url):
    val=read(LAB/"validation.json");study=read(LAB/"blind.json")
    old=val["before"]["mean"];new=val["after"]["mean"]
    widths="、".join(str(r["width"]) for r in study["actual"])
    held_widths=[study["actual"][n-1]["width"] for n in val["holdout"]]
    before_width=val["before"]["prediction"]["width"];after_width=val["after"]["prediction"]["width"]
    counts=val["after"]["counts"]
    return f"""<section class="area" id="star-study"><h2>写到第二个「星」时，一行有多宽</h2>
<p>动笔前预测从「我」到末个「星」宽 {before_width} 个纸面像素，你的五遍依次宽 {widths}。预测含句号，五遍实写均未见独立句号，宽度统计统一量到「星」。</p>
<figure class="compact"><img class="wide" src="{url(FIGURE)}" alt="动笔前预测、校准版和五行手写原照在蓝线上对齐，列出行宽与两个星的间距"></figure>
<p>前两遍中选取了 26 个字样及标点。后三遍可分清的 {counts["center"]} 组相邻字，中心距平均误差从 {old["center"]:.2f} 降到 {new["center"]:.2f} 个纸面像素，{counts["outline"]} 个汉字的平均轮廓偏差从字高的 {old["outline"]:.2f}% 降到 {new["outline"]:.2f}%。校准版整行宽 {after_width}，仍短于后三遍的 {min(held_widths)}–{max(held_widths)}。相接的「窗边」「朋友」「头看」依原行保留，难以归属到单字的笔画从相应统计中排除。</p>
<h3>{NEXT}</h3><img class="detail" src="{url(PREVIEW)}" alt="新一句在原空白横线信纸上的试写局部">
<p>这句把「星星」放到逗号前，三个「看」分别在不同的位置。试写使用已采集的个人字样。</p>
<div class="controls"><button id="try-stars-next" type="button" disabled>在横线纸上试写新句</button></div></section>"""


if __name__=="__main__":
    m,_=sealed();row=[]
    one_page(PROMPT,m["seed"],LAB/"calibrated.png",trace=row,revision=17,paper_name="ruled")
    val=comparison(m,row);grid(read(LAB/"blind.json"),val);rec=next_sentence()
    print(rec["created"],rec["sha256"]["page"])
