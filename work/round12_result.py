"""Compare the original and calibrated sentence and save a new all-handwritten test."""
from PIL import Image, ImageDraw

from generate_text import one_page
from paper_render import OUT, mask_data
from review_pages import normalize
from round2_figures import font
from round2_freeze import dump_trace
from round8_study import PAD
from round9_result import seal_trial, verify_trial
from round12_study import (ASK, BASES, FREEZE as PRIOR, LAB, PITCH, ROOT, TEXT, TIME, clear, observed,
                           read, save_json, score, sealed, sha)

NEXT="我看了看时间，朋友还在窗边看书。"
SEED=2026113013
FREEZE=ROOT/"round13-blind"
PAGE=OUT/"我看了看时间横线信纸试写.png"
PREVIEW=OUT/"我看了看时间试写局部.png"
FIGURE=OUT/"我问朋友这段时间五遍亲笔与预测对照.png"


def comparison():
    meta,prior=sealed()
    study=read(LAB/"blind.json")
    patch=read(LAB/"profile.json")
    assert study["frozen"]==meta["sha256"] and patch["prior_prediction"]==meta["sha256"]["page"]
    assert study["traces"]==[sha(LAB/f"observed-{n}.npz") for n in range(1,6)]
    assert patch["train"]==[1,2] and patch["traces"]==study["traces"][:2]
    for form in [*patch["forms"].values(),patch["measured_han"]["间"]]:
        for png,src in zip(form["bank"],form["sources"],strict=True):
            n,i=src["line"],src["index"]
            assert n in (1,2) and src["paper_line"]==n+10 and clear(n,i)
            ch,mask,box=observed(n)[i]
            assert ch==form.get("char","间") and png==mask_data(mask) and src["box"]==box
    trial=[]
    one_page(TEXT,meta["seed"],LAB/"calibrated.png",revision=22,paper_name="ruled",trace=trial)
    dump_trace(LAB/"calibrated-glyphs.npz",trial)
    val=dict(blind=sha(LAB/"blind.json"),profile=sha(LAB/"profile.json"),train=[1,2],holdout=[3,4,5],
             before=study["held"],after=score(trial,(3,4,5)),trace=sha(LAB/"calibrated-glyphs.npz"),
             fitted_forms=sum(len(v["bank"]) for v in patch["forms"].values()),
             day_forms=len(patch["measured_han"]["间"]["bank"]))
    save_json(LAB/"validation.json",val,keep=True)
    return study,val,prior,trial


def grid(study,val,prior,trial):
    geom=read(ROOT/"round7"/"blank-geometry.json")
    rows=[]
    for title,key,tr,path in (("动笔前试写","before",prior,PRIOR/"prediction.png"),
                              ("两遍校准后","after",trial,LAB/"calibrated.png")):
        im=Image.fromarray(normalize(Image.open(path).convert("RGB"),geom))
        rows.append((title,val[key]["prediction"],tr,im,0,PITCH))
    photo=Image.open(LAB/"registered-photo.png").convert("RGB")
    for n,m in enumerate(study["actual"],1):
        rows.append(("亲笔第"+"一二三四五"[n-1]+"遍",m,observed(n),photo,PAD,BASES[n-1]))
    board=Image.new("RGB",(1240,804),"#fafaf7")
    d=ImageDraw.Draw(board)
    ink,muted,rule="#243c35","#456058","#ced9d1"
    d.text((28,18),TEXT,font=font(32),fill=ink)
    d.text((29,68),"按「我」的左边缘和横线对齐，保留原来的大小和字距。绿框标出「间」中央的同一比例区域。",font=font(19),fill=muted)
    for x,label in ((927,"问"),(1028,"间"),(1153,"整行宽")):
        d.text((x,120),label,font=font(19),anchor="mm",fill=muted)
    for j,(label,m,tr,im,pad,base) in enumerate(rows):
        y=143+82*j
        d.line((28,y,1210,y),fill=rule,width=2 if j in (0,2,4) else 1)
        d.text((29,y+41),label,font=font(19),anchor="lm",fill=ink)
        left=m["boxes"][0][0]+pad-6
        strip=im.crop((left,base-44,left+481,base+9))
        board.paste(strip.resize((703,77),Image.Resampling.LANCZOS),(142,y+2))
        for idx,x in ((ASK,927),(TIME,1028)):
            x0=(m["boxes"][idx][0]+m["boxes"][idx][2])//2+pad-22
            y0=base-43
            inset=im.crop((x0,y0,x0+44,y0+48)).resize((70,76),Image.Resampling.LANCZOS)
            if idx==TIME:
                l,t,r,b=m["day"]["aperture"]
                ox,oy=tr[idx][2][:2]
                draw=ImageDraw.Draw(inset)
                draw.rectangle(((ox+l+pad-x0)*70/44,(oy+t-y0)*76/48,
                                (ox+r+pad-x0)*70/44,(oy+b-y0)*76/48),outline="#3b8d73",width=1)
            board.paste(inset,(x-35,y+3))
        d.text((1153,y+41),str(m["width"]),font=font(23),anchor="mm",fill=ink)
    d.text((29,729),"前两遍用于校准，后三遍单独检验。行宽含逗号与句号，单位为校正透视后的纸面像素。",font=font(17),fill=muted)
    d.text((29,761),"第一遍「间看」、第五遍「时间」的笔画相接。「间」的独立轮廓比较采用第三、第四遍。",font=font(17),fill=muted)
    board.save(FIGURE)


def next_sentence():
    rec=seal_trial(FREEZE,PAGE,PREVIEW,NEXT,SEED,22,None,PRIOR,
                   ["round12/profile.json","originals/round12-writing.jpg","round12_study.py",
                    "round12_fit.py","round12_result.py","round9_result.py"])
    assert all(c["source"]!="SDT" for c in rec["sources"])
    assert any(c["c"]=="间" and c["source"]=="round12" and c["line"]==2 for c in rec["sources"])
    return rec


def verify_freeze():
    return verify_trial(FREEZE,PAGE,PREVIEW,NEXT,SEED,22,None)


def html(url):
    v=read(LAB/"validation.json")
    a,b=v["before"]["mean"],v["after"]["mean"]
    widths=[r["width"] for r in read(LAB/"blind.json")["actual"]]
    return f"""<section class="area" id="time-study"><h2>「时间」的字形和整行的松紧</h2>
<p>动笔前已保存「我问朋友，这段时间看了几本书。」的试写。原试写里的「问」取自亲笔，「间」由本机模型推测。现在可以直接调用第二遍的亲笔「间」。</p>
<figure class="compact"><img class="wide" src="{url(FIGURE)}" alt="原试写、两遍校准后的试写和五遍亲笔，右侧放大问和间并列出整行宽度"></figure>
<p>五遍亲笔的宽度为 {'、'.join(map(str,widths))} 个纸面像素。用前两遍校准后，后三遍中 {v['after']['counts']['gaps']} 处可独立辨认的字距平均误差从 {a['gaps']:.1f} 降到 {b['gaps']:.1f}，整行宽度的平均误差从 {a['width']:.1f} 增至 {b['width']:.1f}。校准时避开了「朋」「友」相接的笔画，这两个位置沿用较早的亲笔。</p>
<p>后三遍中「问」的轮廓偏差从字高的 {a['outline_问']:.1f}% 降到 {b['outline_问']:.1f}%。两枚可完整量取的「间」从 {a['outline_间']:.1f}% 增至 {b['outline_间']:.1f}%。绿框内墨迹纵向跨度的平均误差从 {a['day_height']:.1f} 降到 {b['day_height']:.1f} 个纸面像素。</p>
<h3>{NEXT}</h3><img class="detail" src="{url(PREVIEW)}" alt="用亲笔字样生成我看了看时间，朋友还在窗边看书">
<p>这句里的字和标点全部取自你的原稿。对照五遍实写的结果见本页「熟字重新组句后，整行写得多宽」。</p>
<div class="controls"><button id="try-reading-next" type="button" disabled>试写「我看了看时间」</button></div></section>"""


if __name__=="__main__":
    grid(*comparison())
    rec=next_sentence()
    print(rec["created"],rec["sha256"]["page"])
