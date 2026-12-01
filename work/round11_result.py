"""Compare the new 问 against the untouched repetitions, then seal a new 间."""
from PIL import Image, ImageDraw

from generate_text import one_page
from paper_render import OUT, mask_data
from review_pages import normalize
from round2_figures import font
from round9_result import seal_trial, verify_trial
from round11_study import (FREEZE as PRIOR, LAB, PAD, PITCH, QUESTION, ROOT, TEXT, base_for,
                           clear, dump_trace, observed, read, save_json, score, sealed, sha)

NEXT = "我问朋友，这段时间看了几本书。"
SEED = 2026113012
FREEZE = ROOT/"round12-blind"
PAGE = OUT/"我问朋友这段时间横线信纸试写.png"
PREVIEW = OUT/"我问朋友这段时间试写局部.png"
FIGURE = OUT/"朋友问我五遍亲笔与预测对照.png"


def comparison():
    meta,prior = sealed()
    study = read(LAB/"blind.json")
    patch = read(LAB/"profile.json")
    assert study["frozen"] == meta["sha256"]
    assert study["traces"] == [sha(LAB/f"observed-{n}.npz") for n in range(1,6)]
    assert patch["train"] == [1,2] and patch["traces"] == study["traces"][:2]
    assert patch["prior_prediction"] == meta["sha256"]["page"]
    for form in [*patch["forms"].values(),patch["measured_han"]["问"]]:
        for png,src in zip(form["bank"],form["sources"],strict=True):
            n,i = src["line"],src["index"]
            assert n in (1,2) and src["paper_line"]==n+5 and clear(n,i)
            assert png==mask_data(observed(n)[i][1]) and src["box"]==observed(n)[i][2]
    trial = []
    one_page(TEXT,meta["seed"],LAB/"calibrated.png",revision=21,paper_name="ruled",trace=trial)
    dump_trace(LAB/"calibrated-glyphs.npz",trial)
    v = dict(blind=sha(LAB/"blind.json"),profile=sha(LAB/"profile.json"),train=[1,2],
             holdout=[3,4,5],before=study["held"],after=score(trial,(3,4,5)),
             fitted_forms=sum(len(v["bank"]) for v in patch["forms"].values()),
             question_forms=len(patch["measured_han"]["问"]["bank"]),
             trace=sha(LAB/"calibrated-glyphs.npz"))
    save_json(LAB/"validation.json",v,keep=True)
    return study,v,prior,trial


def grid(study,val,prior,trial):
    geom = read(ROOT/"round7"/"blank-geometry.json")
    rows = []
    for label,key,tr,path in (("动笔前试写","before",prior,PRIOR/"prediction.png"),
                              ("两遍校准后","after",trial,LAB/"calibrated.png")):
        im = Image.fromarray(normalize(Image.open(path).convert("RGB"),geom))
        rows.append((label,val[key]["prediction"],tr,im,0,PITCH))
    raw = Image.open(LAB/"registered-photo.png").convert("RGB")
    for n,m in enumerate(study["actual"],1):
        rows.append(("亲笔第"+"一二三四五"[n-1]+"遍",m,observed(n),raw,PAD,base_for(n)))
    board = Image.new("RGB",(1300,852),"#fafaf7")
    d = ImageDraw.Draw(board)
    ink, muted, rule = "#243c35","#456058","#ced9d1"
    d.text((28,19),TEXT,font=font(31),fill=ink)
    d.text((29,68),"七行按「朋」的左边缘和蓝线对齐，保留相同的纸面比例。橙框标出「问」左上的点，绿框标出内「口」的主体。",font=font(18),fill=muted)
    for x,head in ((877,"问 · 放大"),(1004,"左上点高"),(1116,"了到几"),(1230,"整行宽")):
        d.text((x,119),head,font=font(17),anchor="mm",fill=muted)
    for j,(label,m,tr,im,pad,base) in enumerate(rows):
        y=141+j*87
        d.line((29,y,1272,y),fill=rule,width=2 if j in (0,2,4) else 1)
        d.text((29,y+43),label,font=font(19),anchor="lm",fill=ink)
        left=m["boxes"][0][0]+pad-8
        strip=im.crop((left,base-48,left+442,base+11))
        board.paste(strip.resize((644,81),Image.Resampling.LANCZOS),(151,y+3))
        bx,by,br,bb=m["boxes"][QUESTION]
        x0=(bx+br)//2+pad-24
        y0=base-44
        inset=im.crop((x0,y0,x0+49,y0+52)).resize((78,83),Image.Resampling.LANCZOS)
        mark=ImageDraw.Draw(inset)
        q=m["question"]
        ox,oy=tr[QUESTION][2][:2]
        for name,color in (("dot_box","#b75a2b"),("inner_box","#27856c")):
            l,t,r,b=q[name]
            mark.rectangle(((ox+l+pad-x0)*78/49-1,(oy+t-y0)*83/52-1,
                            (ox+r+pad-x0)*78/49+1,(oy+b-y0)*83/52+1),outline=color,width=1)
        board.paste(inset,(838,y+2))
        for cx,value in ((1004,q["dot_height"]),(1116,m["gaps"][9]),(1230,m["width"])):
            d.text((cx,y+43),str(value),font=font(23),anchor="mm",fill=ink)
    d.text((29,764),"前两遍用于校准，后三遍用于检验。右侧数字单位为纸面像素。行宽从「朋」量到句号，「了到几」量两字墨迹的净距。",font=font(17),fill=muted)
    d.text((29,800),"第四遍的「友」与「问」在左竖附近相接。该遍只量「问」的左上点和内口，单字外轮廓统计采用第三、第五遍。",font=font(17),fill=muted)
    board.save(FIGURE)


def next_sentence():
    record = seal_trial(FREEZE,PAGE,PREVIEW,NEXT,SEED,21,"间",PRIOR,
                        ["round11/profile.json","round11/component-refs.npz","originals/round11-writing.jpg",
                         "round11_fit.py","round11_study.py","round11_result.py"])
    sources=record["sources"]
    assert [c["c"] for c in sources if c["source"]=="SDT"]==["间"]
    assert any(c["c"]=="问" and c["source"]=="round11" and c["line"] in (1,2) for c in sources)
    return record


def verify_freeze():
    return verify_trial(FREEZE,PAGE,PREVIEW,NEXT,SEED,21,"间")


def html(url):
    study=read(LAB/"blind.json")
    val=read(LAB/"validation.json")
    a,b=[val[key]["mean"] for key in ("before","after")]
    p,q=[val[key]["prediction"] for key in ("before","after")]
    widths="、".join(str(r["width"]) for r in study["actual"])
    dot=[r["question"]["dot_height"] for r in study["actual"]]
    return f"""<section class="area" id="question-study"><h2>「问」的左上点、内口和句尾字距</h2>
<p>动笔前的「问」借用了亲笔「闪」作风格参考。它的左上点高 {p['question']['dot_height']} 个纸面像素，五遍亲笔里只有 {min(dot)}～{max(dot)} 个。前两遍各提供一个可直接调用的「问」。</p>
<figure class="compact"><img class="wide" src="{url(FIGURE)}" alt="同一纸面比例的两版试写及五遍原稿，附问的局部放大、点高、了到几的净距和整行宽"></figure>
<p>后三遍里，左上点高度的平均误差从 {a['question_dot_height']:.1f} 降到 {b['question_dot_height']:.1f} 个纸面像素。内口主体高度的误差从 {a['question_inner_height']:.1f} 降到 {b['question_inner_height']:.1f}，宽度的误差从 {a['question_inner_width']:.1f} 增至 {b['question_inner_width']:.1f}。第四遍「友」的收笔与门框左竖相接，所以完整单字轮廓只比较第三、第五遍，平均偏差从字高的 {a['question_outline']:.1f}% 降到 {b['question_outline']:.1f}%。</p>
<p>「灯闪了几下」四处字距在后三遍的平均误差从 {a['ending_gaps']:.1f} 降到 {b['ending_gaps']:.1f} 个纸面像素。五遍整行的宽度依次为 {widths}，句末都有句号。原试写宽 {p['width']}，按前两遍校准后宽 {q['width']}。后三遍整行宽度的平均误差从 {a['width']:.1f} 增至 {b['width']:.1f}。</p>
<h3>{NEXT}</h3><img class="detail" src="{url(PREVIEW)}" alt="在横线信纸上试写我问朋友，这段时间看了几本书">
<p>保存上图时，「问」来自本轮亲笔，「间」由模型参考亲笔「问」推测。后续五遍实写的对照见本页「时间」一节。</p>
<div class="controls"><button id="try-time-next" type="button" disabled>试写「这段时间」</button></div></section>"""


if __name__ == "__main__":
    grid(*comparison())
    result=next_sentence()
    print(result["created"],result["sha256"]["page"])
