"""Compare the three untouched repetitions and seal a new sentence with one unseen glyph."""
from datetime import datetime, timedelta, timezone
from shutil import copyfile

from PIL import Image, ImageDraw

from generate_text import current_profile, load_assets, one_page
from paper_render import OUT, mask_data
from review_pages import normalize
from round2_figures import font
from round2_freeze import dump_trace
from round8_result import paper_preview, source_of
from round9_study import (FREEZE as PRIOR_SEAL, LAB, OLD, PAD, PITCH, ROOT, TEXT, base_for,
                          load_trace, observed, read, save_json, score, sealed, sha)

NEXT="我抬头看了看，窗外的星星闪了闪。"
SEED=2026113010
FREEZE=ROOT/"round10-blind"
PAGE=OUT/"窗外星星闪了闪横线信纸试写.png"
PREVIEW=OUT/"窗外星星闪了闪试写局部.png"
FIGURE=OUT/"朋友抬头看星星五遍亲笔与预测对照.png"


def comparison():
    study=read(LAB/"blind.json")
    m,_=sealed()
    assert study["frozen"]==m["sha256"]
    assert study["traces"]==[sha(LAB/f"observed-{n}.npz") for n in range(1,6)]
    profile=read(LAB/"profile.json")
    assert profile["train"]==[1,2] and profile["traces"]==study["traces"][:2]
    source_rows={n:observed(n) for n in profile["train"]}
    for form in profile["forms"].values():
        for png,entry in zip(form["bank"],form["sources"]):
            c,a,_=source_rows[entry["line"]][entry["index"]]
            assert form["char"]==c and png==mask_data(a)
    row=[]
    one_page(TEXT,m["seed"],LAB/"calibrated.png",trace=row,revision=18,paper_name="ruled")
    dump_trace(LAB/"calibrated-glyphs.npz",row)
    held=(3,4,5)
    out=dict(blind=sha(LAB/"blind.json"),profile=sha(LAB/"profile.json"),train=[1,2],holdout=list(held),
             fitted_forms=sum(len(f["bank"]) for f in profile["forms"].values()),
             before=study["held"],after=score(row,held),human_outline=study["human_outline"],
             human_count=study["human_count"],calibrated_trace=sha(LAB/"calibrated-glyphs.npz"))
    save_json(LAB/"validation.json",out,keep=True)
    return study,out


def grid(study,val):
    geom=read(ROOT/"round7"/"blank-geometry.json")
    rows=[]
    for label,item,path in (("动笔前预测","before",PRIOR_SEAL/"prediction.png"),
                            ("校准后试写","after",LAB/"calibrated.png")):
        m=val[item]["prediction"]
        im=Image.fromarray(normalize(Image.open(path).convert("RGB"),geom))
        rows.append((label,m,im,m["boxes"][0][0],PITCH))
    photo=Image.open(LAB/"registered-photo.png")
    for n,m in enumerate(study["actual"],1):
        rows.append(("亲笔第"+"一二三四五"[n-1]+"遍",m,photo,m["boxes"][0][0]+PAD,base_for(n)))
    board=Image.new("RGB",(1190,807),"#fafaf7")
    d=ImageDraw.Draw(board);ink="#203a34";muted="#48625a";rule="#cbd6cc"
    d.text((28,21),TEXT,font=font(33),fill=ink)
    d.text((29,75),"按「朋」的左边缘和所在蓝线对齐，七行使用同一纸面比例。前两遍用于校准，后三遍用于检验。",font=font(18),fill=muted)
    cols=[(897,"行宽"),(1004,"星到逗号"),(1116,"看到句号")]
    for x,head in cols:d.text((x,124),head,anchor="mm",font=font(18),fill=muted)
    for j,(label,m,im,left,base) in enumerate(rows):
        y=146+79*j
        d.line((29,y,1160,y),fill=rule,width=2 if j in (0,2,4) else 1)
        d.text((29,y+40),label,anchor="lm",font=font(19),fill=ink)
        patch=im.crop((left-7,base-47,left+453,base+10)).resize((673,77),Image.Resampling.LANCZOS)
        board.paste(patch,(159,y+1))
        for (x,_),v in zip(cols,(m["width"],m["gaps"][6],m["gaps"][12])):
            d.text((x,y+40),str(v),anchor="mm",font=font(24),fill=ink)
    d.text((29,718),"行宽从「朋」量到「。」。后两列是相邻墨迹边缘之间的净距，单位为校正透视后的纸面像素。",font=font(17),fill=muted)
    d.text((29,755),"下方五行来自你的整行原照，保留了与蓝线相交的笔画。",font=font(17),fill=muted)
    board.save(FIGURE)


def verify_trial(folder,page,preview,text,seed,revision,new_char):
    rec=read(folder/"prediction.json")
    assert (rec["text"],rec["seed"],rec["revision"],rec["paper"])==(text,seed,revision,"ruled")
    for name,path in (("page",page),("page",folder/"prediction.png"),("preview",preview),
                      ("preview",folder/"preview.png"),("blank",OLD/"review-blank.jpg"),
                      ("inputs",folder/"inputs.json"),("inferred",folder/"inferred.json"),("trace",folder/"glyphs.npz")):
        assert sha(path)==rec["sha256"][name],path
    for name,h in read(folder/"inputs.json").items():
        assert any(path.is_file() and sha(path)==h for path in (folder/"source"/name,ROOT/name)),name
    tr=load_trace(folder/"glyphs.npz");inferred=read(folder/"inferred.json")
    assert list(inferred)==([new_char] if new_char else [])
    assert "".join(c for c,_,_ in tr)==text
    if new_char:
        used={mask_data(a) for c,a,_ in tr if c==new_char}
        assert len(set(inferred[new_char]))==2
        assert len(used)==min(2,text.count(new_char)) and used<=set(inferred[new_char])
    assert rec["sources"]==source_of(tr,text,revision,inferred)
    return rec


def seal_trial(folder,page,preview,text,seed,revision,new_char,previous,extra):
    args=(folder,page,preview,text,seed,revision,new_char)
    if (folder/"prediction.json").exists():return verify_trial(*args)
    folder.mkdir(exist_ok=True)
    words=set(text)-set(load_assets(current_profile(revision))["bank"])
    assert words==({new_char} if new_char else set())
    names=set(read(previous/"inputs.json"))|set(extra)
    inputs={}
    for name in sorted(names):
        path=ROOT/name
        inputs[name]=sha(path)
        phase=path.relative_to(ROOT).parts[0]
        if path.suffix==".py" or (phase.startswith("round") and phase[5:].isdigit() and int(phase[5:])>=7):
            dest=folder/"source"/name;dest.parent.mkdir(parents=True,exist_ok=True);copyfile(path,dest)
    save_json(folder/"inputs.json",inputs,keep=True)
    row=[]
    one_page(text,seed,page,folder/"inferred.json",revision=revision,paper_name="ruled",trace=row)
    dump_trace(folder/"glyphs.npz",row)
    sources=source_of(row,text,revision,read(folder/"inferred.json"))
    changed=paper_preview(page,preview,row)
    copyfile(page,folder/"prediction.png");copyfile(preview,folder/"preview.png")
    hashes={k:sha(p) for k,p in (("page",page),("preview",preview),("blank",OLD/"review-blank.jpg"),
                                ("inputs",folder/"inputs.json"),("trace",folder/"glyphs.npz"),("inferred",folder/"inferred.json"))}
    rec=dict(text=text,seed=seed,revision=revision,paper="ruled",sha256=hashes,sources=sources,
             changed=changed,outside=0,created=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"))
    save_json(folder/"prediction.json",rec,keep=True)
    return verify_trial(*args)


def verify_freeze():
    return verify_trial(FREEZE,PAGE,PREVIEW,NEXT,SEED,18,"闪")


def next_sentence():
    extra=["round9/profile.json","round9/style-refs.npz","round7/seat-refs.npz","round7/review-refs.npz"]
    return seal_trial(FREEZE,PAGE,PREVIEW,NEXT,SEED,18,"闪",PRIOR_SEAL,extra)


def html(url):
    d=read(LAB/"validation.json")
    actual=read(LAB/"blind.json")["actual"]
    a=d["before"]["mean"];b=d["after"]["mean"]
    prev=d["before"]["prediction"];now=d["after"]["prediction"]
    def spread(field,index):
        values=[r[field][index] for r in actual]
        return f"{min(values)}～{max(values)}"
    held_widths="、".join(str(actual[n-1]["width"]) for n in d["holdout"])
    return f"""<section class="area" id="look-study"><h2>三个「看」的写法和标点前的留白</h2>
<p>你写了五遍「{TEXT}」。最后一个「星」到逗号留了 {spread("gaps",6)} 个纸面像素，最后一个「看」到句号留了 {spread("gaps",12)} 个。动笔前试写在这两处分别留了 {prev["gaps"][6]} 和 {prev["gaps"][12]} 个。</p>
<figure class="compact"><img class="wide" src="{url(FIGURE)}" alt="原预测、校准版和五遍亲笔按同一蓝线对齐，附行宽和标点净距"></figure>
<p>句末的「看」五遍都很稳，宽 {spread("widths",12)}，高 {spread("heights",12)} 个纸面像素。动笔前试写宽 {prev["widths"][12]}、高 {prev["heights"][12]}，字形偏宽。部分「头看」和「也看」笔画相接，整行图保留原貌，相接处未计入单字轮廓误差。</p>
<p>用前两遍的 {d["fitted_forms"]} 个字样及标点校准后，在后三遍可分清的 {d["after"]["counts"]["centers"]} 组相邻字上，中心距平均误差从 {a["centers"]:.2f} 降到 {b["centers"]:.2f} 个纸面像素。汉字轮廓平均偏差由字高的 {a["outline"]:.2f}% 降到 {b["outline"]:.2f}%。校准版行宽 {now["width"]}，后三遍实写为 {held_widths}。逗号到「我」的净距平均误差由 {a["comma_next"]:.2f} 变为 {b["comma_next"]:.2f} 个纸面像素。</p>
<h3>{NEXT}</h3>
<img class="detail" src="{url(PREVIEW)}" alt="含有两个推测字形「闪」的横线纸试写">
<p>保存上图时，「闪」在已核对的字库中缺样，图中的两个「闪」均由模型推测。如今离线试写已能调用后来采集的亲笔「闪」。</p>
<div class="controls"><button id="try-flash-next" type="button" disabled>试写「星星闪了闪」</button></div></section>"""


if __name__=="__main__":
    study,val=comparison()
    grid(study,val)
    rec=next_sentence()
    print(rec["created"],rec["sha256"]["page"],"changed",rec["changed"])
