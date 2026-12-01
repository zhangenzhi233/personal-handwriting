"""Display the five-line comparison, vetted prose glyphs, and a new ruled-paper prediction."""
from datetime import datetime, timedelta, timezone
import json
from shutil import copyfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from generate_text import one_page,current_profile,load_assets
from ink_samples import OLD,image_for,ROOT
from operator_study import save_json
from paper_render import OUT,projected_ink
from review_glyphs import mask
from round2_figures import assemble,font,paste_ink
from round2_freeze import dump_trace,sha
from round7_study import LAB,SEAL,COMMA,TEXT,layout,rows,score,seal

NEXT="我和朋友坐在窗边，抬头看星星。"
NEXT_SEED=2026113008
NEXT_DIR=ROOT/"round8-blind"
NEXT_PAGE=OUT/"窗边看星星横线信纸试写.png"
PREVIEW=OUT/"窗边看星星试写局部.png"
GRID=OUT/"前方有座桥五遍与预测对照.png"
CATALOG=OUT/"三页书评亲笔字样.png"


def read(name):return json.loads((LAB/name).read_text(encoding="utf8"))


def grid(before,trial,real):
    items=[("动笔前预测",before),("前两遍校准",trial),*[(f"亲笔第{n}遍",r) for n,r in zip("一二三四五",real)]]
    board=Image.new("RGB",(1130,848),"#ffffff");d=ImageDraw.Draw(board)
    green="#254a3d";muted="#53685e"
    d.text((24,16),TEXT,font=font(30),fill=green)
    d.text((26,64),"各行按首字对齐，保留同一纸面比例和每一笔的实际位置。",font=font(17),fill=muted)
    for x,h in zip((815,915,1034),("整行宽","「座」宽","后半句抬高")):
        d.text((x,108),h,font=font(17),anchor="mm",fill=green)
    for j,(label,row) in enumerate(items):
        y=130+91*j;center=y+43
        d.line((25,y,1101,y),fill="#cbd9d2",width=2 if j in (0,2,4) else 1)
        d.text((26,center),label,anchor="lm",font=font(20),fill=green)
        paste_ink(board,assemble(row),159,center,1.55)
        m=layout(row)
        for x,v in zip((815,915,1034),[m["width"],m["widths"][3],m["lift"]]):
            d.text((x,center),f"{v:g}",font=font(20),fill=green,anchor="mm")
    d.text((26,779),"单位为纸面像素。前两遍参与校准，后三遍用于检验。抬高量取逗号两侧汉字底缘的中位数之差。",font=font(16),fill=muted)
    d.text((26,807),"第三遍后一个「桥」与「边」、第四遍的「方」与「有」局部相接，整行图保留了这两处。",font=font(16),fill=muted)
    board.save(GRID)


def catalog():
    p=read("review-profile.json");bychar={}
    for q in p["sources"]:bychar.setdefault(q["c"],q)
    candidates={v["id"]:v for v in read("review-candidates.json")}
    ordered=list(bychar.values());columns=16;cw,ch=67,67
    board=Image.new("RGB",(columns*cw+40,117+((len(ordered)+columns-1)//columns)*ch),"white");d=ImageDraw.Draw(board)
    d.text((23,12),"三页书评里的亲笔字样",font=font(30),fill="#23473c")
    d.text((24,65),f"共 {len(p['sources'])} 个已核对的字样。这里每种展示一例，下方是对应文字。",font=font(18),fill="#566d60")
    for i,q in enumerate(ordered):
        x=20+(i%columns)*cw;y=107+(i//columns)*ch
        if i%columns==0:d.line((20,y,board.width-20,y),fill="#dfebe4")
        im=image_for(mask(candidates[q["id"]]),1.07);im.thumbnail((59,40))
        board.paste(im,(x+(cw-im.width)//2,y+(46-im.height)//2))
        d.text((x+cw//2,y+51),q["c"],font=font(13),fill="#4c695c",anchor="mm")
    board.save(CATALOG)


def evaluate():
    m,before=seal();real=rows();blind=read("blind.json");assert sha(LAB/"observed.npz")==blind["trace"]
    trial=[];normal=[]
    one_page(TEXT,m["seed"],LAB/"first-two-trial.png",trace=trial,revision=16,calibration_trial=True)
    one_page(TEXT,m["seed"],LAB/"normal-current.png",trace=normal,revision=16)
    held=real[2:]
    result=dict(train=[1,2],held=[3,4,5],original=blind["held"],trial=score(trial,held,2),adopted=score(normal,held,2),
                human=blind["human"],real=blind["real"],decision="Keep earlier unruled spacing as default. The two-row fit is retained as a measured comparison.",
                source=sha(LAB/"blind.json"),training=sha(LAB/"profile.json"))
    save_json(LAB/"validation.json",result)
    grid(before,trial,real)
    catalog()
    print("spacing and seat",[ (q,round(result[q]["center"],3),round(result[q]["position"]["3"],3)) for q in ("original","trial","adopted")])


def next_sentence():
    NEXT_DIR.mkdir(exist_ok=True)
    meta=NEXT_DIR/"prediction.json";trace=NEXT_DIR/"glyphs.npz";inputs=read("inputs.json")
    if meta.exists():
        record=json.loads(meta.read_text(encoding="utf8"))
        assert record["text"]==NEXT and record["seed"]==NEXT_SEED
        assert all(sha(p)==record[k] for k,p in [("paper_sha256",NEXT_PAGE),("preview_sha256",PREVIEW),("trace_sha256",trace)])
        return record
    row=[]
    one_page(NEXT,NEXT_SEED,NEXT_PAGE,trace=row,revision=16,paper_name="ruled")
    assert "".join(c for c,_,_ in row)==NEXT
    stars=[a for c,a,_ in row if c=="星"];assert len(stars)==2 and not np.array_equal(*stars)
    assets=load_assets(current_profile(16))
    assert all(c in assets["bank"] for c in NEXT)
    g=read("blank-geometry.json")
    layer=np.zeros((g["uv_height"]+1,g["uv_width"]+1),np.float32)
    for _,a,(l,t,r,b) in row:np.maximum(layer[t:b,l:r],a,out=layer[t:b,l:r])
    coverage=projected_ink(layer,g)
    paper=Image.open(OLD/"review-blank.jpg").convert("RGB");page=Image.open(NEXT_PAGE).convert("RGB")
    changed=np.any(np.array(paper)!=np.array(page),axis=2)
    assert not np.any(changed&(coverage==0)) and changed.sum()>1800
    y,x=np.where(changed)
    crop=page.crop((x.min()-20,y.min()-20,x.max()+22,y.max()+22))
    crop.resize((crop.width*2,crop.height*2),Image.Resampling.LANCZOS).save(PREVIEW)
    dump_trace(trace,row)
    record=dict(text=NEXT,seed=NEXT_SEED,revision=16,created=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
                paper_sha256=sha(NEXT_PAGE),preview_sha256=sha(PREVIEW),trace_sha256=sha(trace),blank_sha256=inputs["review-blank"]["sha256"],
                review_profile=sha(LAB/"review-profile.json"),geometry=sha(LAB/"blank-geometry.json"),changed=int(changed.sum()),outside=0,unseen=[],
                sentence_profile=sha(LAB/"profile.json"),stars_from_distinct_exemplars=True)
    save_json(meta,record,keep=True)
    return record


def preserve_prediction(record):
    for name,source,key in (("prediction.png",NEXT_PAGE,"paper_sha256"),("preview.png",PREVIEW,"preview_sha256")):
        copy=NEXT_DIR/name
        if not copy.exists():copyfile(source,copy)
        assert sha(copy)==record[key]
    manifest=NEXT_DIR/"inputs.json"
    if manifest.exists():
        previous=json.loads(manifest.read_text(encoding="utf8"))
        assert all(any(p.is_file() and sha(p)==v for p in (NEXT_DIR/"source"/s,ROOT/s)) for s,v in previous.items())
        return
    previous=json.loads((SEAL/"prediction.json").read_text(encoding="utf8"))["inputs"]
    names={str(s).replace("\\","/") for s in previous}|{"handwriting_context.py","round7/profile.json","round7/review-profile.json",
                                                          "round7/blank-geometry.json","originals/review-blank.jpg","study/browser-bank.json"}
    frozen={}
    for s in sorted(names):
        source=ROOT/s;frozen[s]=sha(source)
        if s.endswith(".py") or s.startswith("round7/"):
            copy=NEXT_DIR/"source"/s;copy.parent.mkdir(parents=True,exist_ok=True);copyfile(source,copy)
    save_json(manifest,frozen,keep=True)


def html(url):
    metrics=read("validation.json");old=metrics["original"];fit=metrics["trial"];p=read("review-profile.json")
    n=sum("\u4e00"<=c<="\u9fff" for c in p["bank"]);marks=" ".join(c for c in p["bank"] if not c.isalnum())
    return f"""<section class="area" id="review-samples"><h2>三页书评与蓝色横线纸</h2>
<p>三页共有 43 行手写内容，包含标题和正文。从中核对了 {len(p["sources"])} 个字样，覆盖 {n} 个不同汉字和四种标点（{marks}）。每个字样均记录了原页、行号和字的位置。压线或涂改后难以辨认的部位留在原照片中。</p>
<figure class="compact"><img class="detail" src="{url(PREVIEW)}" alt="在用户提供的横线纸上生成的新句"></figure>
<p>新句「{NEXT}」使用已采集的个人字样，两个「星」来自不同笔迹。蓝色横线、纸纹和光影取自空白页实拍。</p>
<div class="controls"><button id="try-ruled" type="button" disabled>在横线纸上试写这句</button></div>
<div class="compact"><label for="review-char">查看某个字在书评原稿中的位置</label>
<input id="review-char" list="review-chars" value="星" size="6" autocomplete="off">
<datalist id="review-chars"></datalist><div class="review-locations" id="review-locations" aria-live="polite"></div></div>
<details><summary>查看已核对的汉字和标点</summary><img class="wide" src="{url(CATALOG)}" alt="书评亲笔字形与对应文字"></details></section>
<section class="area" id="seat-study"><h2>{TEXT}</h2>
<p>动笔前推断的「座」宽 27 个纸面像素。五遍亲笔依次宽 27、28、35、29、33。前两遍提供了两种真实写法，后三遍单独检验。原预测的相邻字中心距平均误差为 {old["center"]:.2f} 像素，套用前两遍的字距和字形后为 {fit["center"]:.2f} 像素，普通无格试写沿用此前的排字规则。</p>
<p>五遍逗号后半句分别抬高 0、3.5、6.5、7、12 个纸面像素。本句「座」已可直接选用亲笔字形。两处跨字接笔保留在整行图中，相关位置从单字轮廓与字距统计中排除。</p>
<details><summary>看五遍亲笔、动笔前预测和校准版</summary><img class="wide" src="{url(GRID)}" alt="五遍亲笔与预测的整行图与测量值"></details></section>"""


if __name__=="__main__":
    cv2.setNumThreads(2);evaluate();record=next_sentence();preserve_prediction(record);print(record["created"],record["paper_sha256"])
