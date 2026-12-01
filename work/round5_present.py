import json
import numpy as np
from PIL import Image,ImageDraw
from generate_text import one_page
from paper_render import OUT
from round2_figures import assemble,paste_ink,font
from round2_freeze import dump_trace,sha
from round3_score import ink_box,load_trace
from round5_measure import compare,controls,layout
from round5_extract import extract
from round5_register import LAB
from round5_prediction import TEXT,SEED

NAME="第五轮五遍亲笔与预测对照.png"
PAGE=OUT/"第五轮校准后信纸试写.png"


def read(name):return json.loads((LAB/name).read_text(encoding="utf8"))


def make():
    rules=read("layout.json");assert rules["blind_sha256"]==sha(LAB/"blind-results.json")
    ref=controls();rows=extract();after=[]
    one_page(TEXT,SEED,PAGE,trace=after,revision=5)
    for i,(a,b) in enumerate(zip(ref["current"],after)):
        assert a[0]==b[0] and np.array_equal(a[1],b[1]) and a[2][::2]==b[2][::2]
        assert a[2][1]-b[2][1]==(8 if i>TEXT.index("，") else 0)
    dump_trace(LAB/"adapted.npz",after)
    held=list(zip(range(2,5),rows[2:]))
    old,new=(compare(r,held) for r in (ref["current"],after))
    assert new["lift_mae"]<old["lift_mae"] and new["center"]["mean"]==old["center"]["mean"]
    (LAB/"adapted-results.json").write_text(json.dumps({"fit":[1,2],"test":[3,4,5],"before":old,"after":new,"page_sha256":sha(PAGE)},ensure_ascii=False,indent=2),encoding="utf8")
    board=Image.new("RGB",(1140,910),"white");d=ImageDraw.Draw(board)
    dark,green,muted,line="#253d33","#265c46","#53685c","#d3ded6"
    d.text((34,16),TEXT,font=font(35),fill=dark)
    d.text((36,72),"第五轮 · 同一纸面比例下的事前预测与五遍亲笔",font=font(21),fill=green)
    d.text((35,119),"来源",font=font(16),fill=muted);d.text((174,119),"对齐行首，保留字距与行内高低",font=font(16),fill=muted)
    d.text((933,119),"行宽",font=font(15),fill=muted);d.text((1006,119),"后半句抬高",font=font(15),fill=muted)
    groups=[("第三轮版","事前预测",ref["prior"]),("第四轮版","事前预测",ref["current"])]
    groups.extend((f"亲笔 · 第{i}遍","笔画交叠" if i==5 else "",r) for i,r in enumerate(rows,1))
    groups.append(("第五轮版","前两遍校字底",after))
    for i,(label,note,row) in enumerate(groups):
        y=147+i*87;geo=layout(row);d.line((35,y,1106,y),fill=line)
        d.text((36,y+(12 if note else 23)),label,font=font(20),fill=dark)
        if note:d.text((38,y+47),note,font=font(14),fill=muted)
        start=174+round(1.58*(min(v[2][0] for v in row)-min(b[0] for b in geo["boxes"])))
        paste_ink(board,assemble(row),start,y+43,1.58)
        d.text((935,y+24),str(geo["width"]),font=font(22),fill=green)
        d.text((1031,y+24),f'{geo["lift"]:+g}',font=font(22),fill=green)
    d.line((35,843,1106,843),fill=line)
    d.text((36,862),"右侧单位均为校正角度后的纸面像素。抬高量取逗号两侧汉字底缘的中位数之差。",font=font(16),fill=muted)
    board.save(OUT/NAME,optimize=True)
    print("lift held",old["lift_mae"],new["lift_mae"],"horizontal",old["center"]["mean"],new["center"]["mean"])


def html(url):
    raw=read("blind-results.json");old,new=raw["controls"]["prior"],raw["controls"]["current"];result=read("adapted-results.json")
    pairs=[]
    shape_rows=[]
    for i,ch in enumerate(TEXT):
        if ch=="，":continue
        label=("慢（前）" if i==8 else "慢（后）") if ch=="慢" else ch
        shape_rows.append(f"<tr><td>{label}</td><td>{4 if i in (1,2) else 5}</td><td>{new['shape']['by_position'][str(i)]:.2f}%</td></tr>")
    for i in range(len(TEXT)-1):
        usable=[q for n,q in enumerate(raw["real"]) if n!=4 or i not in (0,1,2)]
        def vals(k):
            actual=[q[k][i] for q in usable]
            return f'{old["layout"][k][i]:g} / {new["layout"][k][i]:g} / {min(actual):g}–{max(actual):g}'
        pairs.append(f"<tr><td>{TEXT[i:i+2]}</td><td>{len(usable)}</td><td>{vals('edge')}</td><td>{vals('center')}</td></tr>")
    return f"""<section class="area" id="fifth"><h2>第五轮 · “驶过了”和逗号后的字底</h2>
<p>五遍亲笔的整行宽度在 433–442 像素之间。两版都在收图前生成，第三轮版宽 444 像素，第四轮版宽 441 像素。字形逐字相同，改变的是间距。第五遍“车”和“驶”的笔画交叠，整行保留原样。</p>
<figure class="compact"><img class="wide" src="{url(OUT/NAME)}" alt="两版预测、五遍亲笔与后半句抬高后的试写"></figure>
<p>68 个可比较的汉字位置，平均轮廓偏差是字高的 {new['shape']['mean']:.2f}%，亲笔各遍之间为 {raw['natural_shape']:.2f}%。67 组可判读的相邻中心距，平均绝对误差从 {old['center']['mean']:.2f} 降到 {new['center']['mean']:.2f} 像素。墨迹边缘间隙误差从 {old['edge']['mean']:.2f} 降到 {new['edge']['mean']:.2f} 像素。</p>
<p>“驶”和“过”在前两遍之间都有约 4 像素空隙，第三遍清楚相接。第四、五遍的接触判断会随浅墨取舍变化。新版样张“过”到“了”留了 9 像素，你的五遍为 4–11 像素。同一行两个“慢”的轮廓差，预测为 {new['layout']['slow_shape']:.2f}%，亲笔在 1.66%–3.96% 之间。</p>
<p>你的五遍后半句依次高出 6、6、8、11、4 像素，预测则低 2 像素。取前两遍把“线，慢”后的汉字抬高 8 像素，在未参与校准的后三遍，前后半句高低差的平均绝对误差从 {result['before']['lift_mae']:.2f} 降到 {result['after']['lift_mae']:.2f} 像素。</p>
<details class="compact"><summary>逐字轮廓、相邻字距与分割原样</summary><div class="tbl"><table><thead><tr><th>字位</th><th>遍数</th><th>两版预测共有的轮廓误差 ÷ 字高</th></tr></thead><tbody>{"".join(shape_rows)}</tbody></table></div><div class="tbl"><table><thead><tr><th>相邻字</th><th>遍数</th><th>边缘间隙<br>第三轮 / 第四轮 / 亲笔范围</th><th>中心距<br>第三轮 / 第四轮 / 亲笔范围</th></tr></thead><tbody>{"".join(pairs)}</tbody></table></div>
<img class="wide" src="{url(LAB/'line-guides.png')}" alt="五行原始笔迹及分割位置"><p class="notes">末遍的“车、驶”不单独评分，涉及它们的三组间距也从计算中剔除。两个分句高低用各自字底中位数比较。末遍用全部字框测得抬高 4 像素，略去交叠两字后为 5 像素。负的边缘间隙表示两字外框在横向相叠。</p></details></section>"""


if __name__=="__main__":make()
