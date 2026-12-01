"""Compare the two changes independently, then seal a sentence in a new order."""
from unittest.mock import patch

from PIL import Image, ImageDraw

from generate_text import current_profile, one_page
from handwriting_context import paper_window
from paper_render import OUT, mask_data
from review_pages import normalize
from round2_figures import font
from round2_freeze import dump_trace
from round8_study import PAD
from round9_result import seal_trial, verify_trial
from round13_study import (BASES, FREEZE as PRIOR, LAB, PITCH, ROOT, TEXT, clear, observed,
                           read, save_json, score, sealed, sha)

NEXT="朋友坐在窗边看书，我抬头看了看时间。"
SEED=2026113014
FREEZE=ROOT/"round14-blind"
PAGE=OUT/"朋友坐在窗边看书横线信纸试写.png"
PREVIEW=OUT/"朋友坐在窗边看书试写局部.png"
FIGURE=OUT/"我看了看时间五遍亲笔与预测对照.png"
LABELS={"before":"动笔前试写","forms":"只换字样","spacing":"只调字距","after":"字样和字距"}


def comparison():
    meta,prior=sealed()
    study=read(LAB/"blind.json")
    fitted=read(LAB/"profile.json")
    assert study["frozen"]==meta["sha256"] and fitted["prior_prediction"]==meta["sha256"]["page"]
    assert study["traces"]==[sha(LAB/f"observed-{n}.npz") for n in range(1,6)]
    assert fitted["train"]==[1,2] and fitted["traces"]==study["traces"][:2]
    for form in fitted["forms"].values():
        for png,src in zip(form["bank"],form["sources"],strict=True):
            n,i=src["line"],src["index"]
            assert n in (1,2) and clear(n,i) and n+10==src["paper_line"]
            c,mask,box=observed(n)[i]
            assert c==form["char"] and box==src["box"] and mask_data(mask)==png

    traces={"before":prior}
    v=dict(train=[1,2],holdout=[3,4,5],blind=sha(LAB/"blind.json"),profile=sha(LAB/"profile.json"),
           before=study["held"],observed_forms=sum(len(f["bank"]) for f in fitted["forms"].values()),
           measured_contexts=len(fitted["advances"]),traces={})
    for version in ("forms","spacing","after"):
        row=[]
        path=LAB/f"{version}.png"
        if version=="after":
            one_page(TEXT,meta["seed"],path,paper_name="ruled",revision=23,trace=row)
        else:
            profile=current_profile(23 if version=="forms" else 22)
            profile["ruled_context"]["advances"]=fitted["advances"] if version=="spacing" else {}
            with patch("generate_text.current_profile",return_value=profile):
                one_page(TEXT,meta["seed"],path,paper_name="ruled",trace=row)
        dump_trace(LAB/f"{version}-glyphs.npz",row)
        traces[version]=row
        v[version]=score(row,(3,4,5))
        v["traces"][version]=sha(LAB/f"{version}-glyphs.npz")
    def masks(version):
        return [mask_data(mask) for _,mask,_ in traces[version]]
    assert masks("spacing")==masks("before") and masks("after")==masks("forms")
    assert v["forms"]["prediction"]["gaps"]==v["before"]["prediction"]["gaps"]
    assert v["after"]["prediction"]["widths"]==v["forms"]["prediction"]["widths"]
    save_json(LAB/"validation.json",v,keep=True)
    return study,v


def grid(study,v):
    geom=read(ROOT/"round7"/"blank-geometry.json")
    rows=[]
    for variant,label in LABELS.items():
        source=PRIOR/"prediction.png" if variant=="before" else LAB/f"{variant}.png"
        im=Image.fromarray(normalize(Image.open(source).convert("RGB"),geom))
        rows.append((label,v[variant]["prediction"],im,0,PITCH))
    im=Image.open(LAB/"registered-photo.png").convert("RGB")
    for n,actual in enumerate(study["actual"],1):
        rows.append(("亲笔第"+"一二三四五"[n-1]+"遍",actual,im,PAD,BASES[n-1]))
    board=Image.new("RGB",(1210,930),"#fafaf7")
    d=ImageDraw.Draw(board)
    ink,muted="#233a33","#486058"
    d.text((26,18),TEXT,font=font(31),fill=ink)
    d.text((27,68),"按第一个字和横线对齐，九行保留相同的纸面比例。绿色短线标出「朋友还在」占的宽度。",font=font(18),fill=muted)
    for x,label in ((1001,"朋友还在"),(1139,"整行宽")):
        d.text((x,122),label,font=font(18),anchor="mm",fill=muted)
    for j,(label,m,im,pad,base) in enumerate(rows):
        y=143+j*80
        d.line((27,y,1180,y),fill="#b8c7bd",width=2 if j in (0,4,6) else 1)
        d.text((27,y+39),label,font=font(18),anchor="lm",fill=ink)
        x0=m["boxes"][0][0]-6
        strip=im.crop((x0+pad,base-45,x0+pad+539,base+10))
        board.paste(strip.resize((744,76),Image.Resampling.LANCZOS),(154,y+1))
        l,r=m["boxes"][7][0],m["boxes"][10][2]
        d.line((154+(l-x0)*744/539,y+77,154+(r-x0)*744/539,y+77),fill="#4c8072",width=2)
        for x,value in ((1001,m["friends"]),(1139,m["width"])):
            d.text((x,y+39),str(value),font=font(22),anchor="mm",fill=ink)
    d.text((27,880),"第一、二遍用于校准，第三至五遍用于检验。右侧单位为校正透视后的纸面像素，整行宽度计入句号。",font=font(17),fill=muted)
    board.save(FIGURE)


def next_sentence():
    rec=seal_trial(FREEZE,PAGE,PREVIEW,NEXT,SEED,23,None,PRIOR,
                   ["round13/profile.json","originals/round13-writing.jpg","round13_study.py",
                    "round13_fit.py","round13_result.py"])
    assert all(c["source"]!="SDT" for c in rec["sources"])
    assert any(c["source"]=="round13" for c in rec["sources"])
    advances=read(LAB/"profile.json")["advances"]
    assert sum(paper_window(NEXT,i,1) in advances for i in range(1,len(NEXT)))>=3
    return rec


def verify_freeze():
    return verify_trial(FREEZE,PAGE,PREVIEW,NEXT,SEED,23,None)


def html(url):
    v=read(LAB/"validation.json")
    actual=read(LAB/"blind.json")["actual"]
    b,a=v["before"]["mean"],v["after"]["mean"]
    return f"""<section class="area" id="reading-study"><h2>熟字重新组句后，整行写得多宽</h2>
<p>动笔前试写的字和标点都有亲笔来源。这一轮用前两遍校准，同一个随机种子分别试了只换字样、只调字距以及同时调整。调字距时保留了原来的字形。</p>
<figure class="compact"><img class="wide" src="{url(FIGURE)}" alt="四份试写及五遍原稿，按同一比例比较整句及朋友还在四字的宽度"></figure>
<p>五遍实写宽度依次为 {'、'.join(str(m['width']) for m in actual)} 个纸面像素。后三遍的整行宽度平均绝对误差，动笔前为 {b['width']:.1f}，只换字样为 {v['forms']['mean']['width']:.1f}，只调字距为 {v['spacing']['mean']['width']:.1f}，两项都调为 {a['width']:.1f}。在能清楚分开的 {v['after']['counts']['gaps']} 处字距上，平均误差由 {b['gaps']:.1f} 变为 {a['gaps']:.1f}。</p>
<h3>{NEXT}</h3><img class="detail" src="{url(PREVIEW)}" alt="熟字换序的新句试写">
<p>这句话把「窗边看书」放到逗号前，把「看了看时间」移到句尾。动笔前的预测已保存。</p>
<div class="controls"><button id="try-window-reading" type="button" disabled>试写「朋友坐在窗边看书」</button></div></section>"""


if __name__=="__main__":
    grid(*comparison())
    result=next_sentence()
    print(result["created"],result["sha256"]["page"])
