"""Make the line and glyph comparison and condition a new 问 on photographed 闪."""
from PIL import Image, ImageDraw

from generate_text import one_page
from paper_render import OUT, mask_data
from review_pages import normalize
from round2_figures import font
from round9_result import seal_trial, verify_trial
from round10_study import (FLASH, FREEZE as PRIOR, LAB, PAD, PITCH, PROMPT, ROOT, TEXT, clear,
                           dump_trace, load_trace, observed, read, save_json, score, sealed, sha)

NEXT="朋友问我窗外的灯闪了几下。"
SEED=2026113011
FREEZE=ROOT/"round11-blind-v20"
PAGE=OUT/"朋友问我窗外的灯横线信纸试写.png"
PREVIEW=OUT/"朋友问我窗外的灯试写局部.png"
FIGURE=OUT/"闪了闪五遍亲笔与预测对照.png"


def comparison():
    m,prior=sealed();study=read(LAB/"blind.json");fit=read(LAB/"profile.json")
    assert study["frozen"]==m["sha256"] and study["traces"]==[sha(LAB/f"observed-{n}.npz") for n in range(1,6)]
    assert fit["prior_prediction"]==m["sha256"]["page"] and fit["traces"]==study["traces"][:2]
    for record in [*fit["forms"].values(),fit["measured_han"]["闪"]]:
        for png,source in zip(record["bank"],record["sources"],strict=True):
            n,i=source["line"],source["index"]
            assert n in (1,2) and clear(n,i) and png==mask_data(observed(n)[i][1])
    tr=[];one_page(PROMPT,m["seed"],LAB/"calibrated.png",revision=19,paper_name="ruled",trace=tr)
    dump_trace(LAB/"calibrated-glyphs.npz",tr)
    val=dict(blind=sha(LAB/"blind.json"),profile=sha(LAB/"profile.json"),train=[1,2],holdout=[3,4,5],
             before=study["held"],after=score(tr,(3,4,5)),measured_flash=len(fit["measured_han"]["闪"]["bank"]),
             fitted_forms=sum(len(f["bank"]) for f in fit["forms"].values()),trace=sha(LAB/"calibrated-glyphs.npz"))
    save_json(LAB/"validation.json",val,keep=True)
    return study,val,prior,tr


def grid(study,val,prior,calibrated):
    geom=read(ROOT/"round7"/"blank-geometry.json")
    rows=[]
    for name,k,path,tr in (("动笔前预测","before",PRIOR/"prediction.png",prior),
                           ("校准后试写","after",LAB/"calibrated.png",calibrated)):
        im=Image.fromarray(normalize(Image.open(path).convert("RGB"),geom))
        rows.append((name,val[k]["prediction"],tr,im,0,PITCH))
    photo=Image.open(LAB/"registered-photo.png")
    for n,m in enumerate(study["actual"],1):
        rows.append(("亲笔第"+"一二三四五"[n-1]+"遍",m,observed(n),photo,PAD,n*PITCH))
    board=Image.new("RGB",(1300,901),"#fafaf7");d=ImageDraw.Draw(board)
    ink="#213c35";muted="#47625a";rule="#cbd8d0"
    d.text((28,20),TEXT,font=font(32),fill=ink)
    d.text((30,68),"五遍照原行展示。前两遍用于校准，后三遍用于检验。右侧放大两个「闪」，细圈标出门框内「人」的顶端。",font=font(18),fill=muted)
    for cx,head in ((879,"前一个闪"),(988,"末一个闪"),(1105,"行宽"),(1228,"了到末闪")):
        d.text((cx,120),head,font=font(17),anchor="mm",fill=muted)
    for j,(label,m,tr,im,pad,base) in enumerate(rows):
        y=144+92*j
        d.line((29,y,1275,y),fill=rule,width=2 if j in (0,2,4) else 1)
        d.text((29,y+45),label,font=font(19),anchor="lm",fill=ink)
        left=m["boxes"][0][0]+pad-7
        raw=im.crop((left,base-47,min(left+517,im.width),base+11))
        board.paste(raw.resize((round(raw.width*1.27),74),Image.Resampling.LANCZOS),(151,y+8))
        for index,center,metrics in zip(FLASH,(879,988),m["flash"]):
            box=m["boxes"][index];x0=(box[0]+box[2])//2+pad-24;y0=base-43
            detail=im.crop((x0,y0,x0+48,y0+52)).resize((80,86),Image.Resampling.LANCZOS)
            board.paste(detail,(center-40,y+3))
            tip=metrics["tip"];ax,ay=tr[index][2][:2]
            x=center-40+(ax+pad+tip[0]-x0+.5)*80/48
            yy=y+3+(ay+tip[1]-y0+.5)*86/52
            d.ellipse((x-4,yy-4,x+4,yy+4),outline="#b4582f",width=1)
        for cx,num in ((1105,m["width"]),(1228,m["gaps"][13])):
            d.text((cx,y+45),str(num),font=font(23),anchor="mm",fill=ink)
    d.text((29,808),"五遍都写到最后一个「闪」收笔。行宽从「我」量到末个「闪」，两张试写图中保留了题句的句号。",font=font(17),fill=muted)
    d.text((29,845),"最后一列是相邻墨迹的净距，单位为纸面像素。第一遍「星」末笔碰到「闪」左竖，这两个字的单字轮廓未用于校准。",font=font(17),fill=muted)
    board.save(FIGURE)


def verify_freeze():
    return verify_trial(FREEZE,PAGE,PREVIEW,NEXT,SEED,20,"问")


def next_sentence():
    draft=ROOT/"round11-blind"
    if (draft/"prediction.json").is_file():
        verify_trial(draft,draft/"prediction.png",draft/"preview.png",NEXT,SEED,19,"问")
    rec=seal_trial(FREEZE,PAGE,PREVIEW,NEXT,SEED,20,"问",PRIOR,
                   ["round10/profile.json","round10/component-refs.npz","round10/review-fixes.json",
                    "round7/review-candidates.json","round7/page2-geometry.json","originals/review-page2.jpg"])
    assert [s["id"] for s in rec["sources"] if s["c"]=="几"]==["r10-book2-11-几"]
    return rec


def html(url):
    study=read(LAB/"blind.json");val=read(LAB/"validation.json")
    p=val["before"]["prediction"];a=val["before"]["mean"];b=val["after"]["mean"]
    widths=[m["flash"][1]["width"] for m in study["actual"]]
    inner_x=[100*m["flash"][1]["x_fraction"] for m in study["actual"]]
    whole="、".join(str(m["width"]) for m in study["actual"])
    return f"""<section class="area" id="flash-study"><h2>五遍「闪了闪」的门框与字距</h2>
<p>动笔前两个「闪」都由模型推测。末个「闪」预测宽 {p["flash"][1]["width"]} 个纸面像素，你的五遍宽 {min(widths)}～{max(widths)} 个。原预测把里面「人」的顶端放在距左缘约 {100*p["flash"][1]["x_fraction"]:.0f}% 字宽的位置，五遍末个「闪」落在约 {min(inner_x):.0f}%～{max(inner_x):.0f}%。</p>
<figure class="compact"><img class="wide" src="{url(FIGURE)}" alt="同一纸面比例的原预测、校准版、五遍亲笔，附两个闪的局部放大、行宽和了到闪的净距"></figure>
<p>五遍均无独立句号，统一量到最后一个「闪」。原预测行宽 {p["width"]}，实写依次为 {whole}。前两遍提供 {val["fitted_forms"]} 个字样及标点，其中三个「闪」轮廓清晰。用后三遍的六个「闪」检验，门框宽度平均误差从 {a["frame_width"]:.2f} 降到 {b["frame_width"]:.2f} 个纸面像素，轮廓平均偏差从字高的 {a["flash_outline"]:.2f}% 降到 {b["flash_outline"]:.2f}%。「人」顶端的上下位置误差为字高的 {100*a["person_y_fraction"]:.1f}% 和 {100*b["person_y_fraction"]:.1f}%。校准版行宽 {val["after"]["prediction"]["width"]}，仍偏长。</p>
<h3>{NEXT}</h3><img class="detail" src="{url(PREVIEW)}" alt="横线纸上的下一句，问由模型推测，闪取自亲笔">
<p>保存上图时，「闪」取自亲笔，模型参考它推测了当时缺样的「问」。「几」取自书评第 2 页第 11 行的「有几句话」。后来补写的两个亲笔「问」现已用于离线试写。</p>
<div class="controls"><button id="try-question-next" type="button" disabled>试写「朋友问我」</button></div></section>"""


if __name__=="__main__":
    grid(*comparison())
    rec=next_sentence()
    print(rec["created"],rec["sha256"]["page"])
