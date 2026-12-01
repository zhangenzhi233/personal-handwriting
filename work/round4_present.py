"""Present the two locked controls, the five real lines, and the spacing-only revision."""
import json
from PIL import Image, ImageDraw
from paper_render import OUT
from round2_figures import assemble, font, paste_ink
from round3_score import ink_box, load_trace
from round4_extract import extract
from round4_measure import get_controls, HAN
from round4_prediction import TEXT
from round4_register import LAB, ORIGINAL

BOARD = OUT / "第四轮五遍亲笔与预测对照.png"


def read(name):
    return json.loads((LAB/name).read_text(encoding="utf8"))


def figure():
    control = get_controls()
    actual = extract()
    after = load_trace(LAB/"calibrated-glyphs.npz")
    observed = read("blind-results.json")["observed"]["rows"]
    calibrated = read("adapted-results.json")
    items = [("第二轮版", "收图前预测", control["prior"]),
             ("第三轮版", "收图前预测", control["current"])]
    items += [(f"亲笔 · 第{i}遍", "用于校距" if i <= 2 else "留出检验", row)
              for i, row in enumerate(actual,1)]
    items += [("第四轮版", "只调整字距", after)]
    board = Image.new("RGB", (1130, 917), "white")
    d = ImageDraw.Draw(board)
    ink, green, grey, rule = "#243b32", "#245c45", "#56665f", "#d9e1db"
    d.text((35,19), TEXT, font=font(36), fill=ink)
    d.text((38,82), "两版事前预测、你的五遍亲笔，以及用前两遍校距后的试写", font=font(20), fill=green)
    d.text((38,129), "来源", font=font(16), fill=grey)
    d.text((191,129), "按同一纸面比例对齐行首", font=font(16), fill=grey)
    d.text((982,129), "墨迹行宽 / px", font=font(16), fill=grey)
    widths = []
    for i,(label, note, row) in enumerate(items):
        top = 157 + i*87
        d.line((36, top, 1093, top), fill=rule)
        d.text((38,top+13), label, font=font(21), fill=ink)
        d.text((40,top+47), note, font=font(15), fill=grey)
        boxes = [ink_box(s) for s in row]
        first = min(b[0] for b in boxes)
        width = max(b[2] for b in boxes) - first
        start = 192 + round(1.71*(min(box[0] for _,_,box in row)-first))
        paste_ink(board,assemble(row),start,top+44,1.71)
        widths.append(width)
        d.text((1027,top+24), str(width), font=font(25), fill=green)
    assert widths[2:7] == [r["width"] for r in observed]
    assert widths[-1] == calibrated["after"]["layout"]["width"]
    d.line((36,853,1093,853),fill=rule)
    d.text((38,869),"亲笔保留了每一行的字形、间距和高低。行宽取校正拍摄角度后的深色墨迹外缘。",font=font(17),fill=grey)
    board.save(BOARD,optimize=True)
    with Image.open(ORIGINAL) as source:
        source.crop((23,1043,481,1318)).save(LAB/"five-as-photographed.png")


def span(values):
    a,b = min(values), max(values)
    return f"{a:g}" if a==b else f"{a:g}–{b:g}"


def html(url):
    blind = read("blind-results.json")
    old = blind["controls"]["prior"]
    new = blind["controls"]["current"]
    actual = blind["observed"]
    rows = actual["rows"]
    adapted = read("adapted-results.json")
    before, after = adapted["before"],adapted["after"]
    checks = []
    for i in HAN:
        label = {7:"慢（前）",8:"慢（后）"}.get(i,TEXT[i])
        k=str(i)
        checks.append(f"<tr><td>{label}</td><td>{old['per_shape'][k]:.2f}%</td><td>{new['per_shape'][k]:.2f}%</td><td>{actual['natural_shape_by_pos'][k]:.2f}%</td></tr>")
    pitches=[]
    for i in range(len(TEXT)-1):
        def cell(metric):
            obs=span([v[metric][i] for v in rows])
            return f"{old['layout'][metric][i]:g} / {new['layout'][metric][i]:g} / {obs}"
        pitches.append(f"<tr><td>{TEXT[i:i+2]}</td><td>{cell('center')}</td><td>{cell('edge')}</td><td>{after['layout']['center'][i]:g}</td></tr>")
    return f"""<section class="area" id="fourth"><h2>第四轮 · 换个字序再写五遍</h2>
<p>收图前，第二轮版和第三轮版已经用同一个随机种子写好“小车过了白线，慢慢驶向路灯”。下面五行亲笔都用来检验这两版。图的最后一行是收图后用前两遍校距的结果。</p>
<figure class="compact"><img class="wide" src="{url(BOARD)}" alt="两版收图前预测、五遍亲笔、校距后的同一句按同一尺度左对齐，各行宽度列在右侧"></figure>
<h3>“灯”的轮廓接近了，逗号的位置还偏左</h3>
<p>60 个汉字位置的平均轮廓偏差从字高的 {old['mean_shape']:.2f}% 降到 {new['mean_shape']:.2f}%。你的五遍两两比较，平均为 {actual['natural_shape']:.2f}%。句末“灯”从 {old['per_shape']['12']:.2f}% 降到 {new['per_shape']['12']:.2f}%。“过”和“驶”也更接近，“向”的偏差从 {old['per_shape']['10']:.2f}% 增到 {new['per_shape']['10']:.2f}%。第三轮版同一行两个“慢”的轮廓差为 {new['layout']['slow_shape']:.2f}%，你自己写的五行在 {min(r['slow_shape'] for r in rows):.2f}%–{max(r['slow_shape'] for r in rows):.2f}% 之间。</p>
<p>第三轮版的“线”和逗号的深色墨迹外框横向重叠 1 像素，你的五遍在这里都有 4–13 像素空隙。你的逗号到第一个“慢”又留了 8–24 像素。五遍中后半句都略高，逗号两侧汉字底缘的中位数相差 3–11.5 像素。两版事前预测里后半句都略低。</p>
<div class="tbl"><table><thead><tr><th>五遍盲比</th><th>第二轮版</th><th>第三轮版</th><th>亲笔参照</th></tr></thead><tbody>
<tr><td>轮廓偏差 ÷ 字高</td><td>{old['mean_shape']:.2f}%</td><td>{new['mean_shape']:.2f}%</td><td>各遍间 {actual['natural_shape']:.2f}%</td></tr>
<tr><td>相邻字中心距平均绝对误差</td><td>{old['center_mae']:.2f} px</td><td>{new['center_mae']:.2f} px</td><td>各遍间 {actual['natural_centers']:.2f} px</td></tr>
<tr><td>相邻墨迹边缘间隙平均绝对误差</td><td>{old['edge_mae']:.2f} px</td><td>{new['edge_mae']:.2f} px</td><td>每遍 12 对</td></tr>
<tr><td>整行宽度</td><td>{old['layout']['width']} px</td><td>{new['layout']['width']} px</td><td>{'、'.join(str(r['width']) for r in rows)} px</td></tr>
</tbody></table></div>
<details class="compact" id="fourth_details"><summary>逐字看轮廓与间距</summary><div class="tbl"><table><thead><tr><th>字位</th><th>第二轮版</th><th>第三轮版</th><th>亲笔各遍间</th></tr></thead><tbody>{''.join(checks)}</tbody></table></div>
<div class="tbl"><table><thead><tr><th>相邻字</th><th>中心距<br>第二轮 / 第三轮 / 亲笔范围</th><th>墨迹边缘间隙<br>第二轮 / 第三轮 / 亲笔范围</th><th>第四轮校距后中心距</th></tr></thead><tbody>{''.join(pitches)}</tbody></table></div>
<p class="notes">字形等比例缩放至 47 像素高，再比较居中轮廓。两字中心距取深色墨迹外框中心的水平距离。边缘间隙为负时，两字外框在横向相叠。五个逗号都能独立测量。间距用校正拍摄角度后的纸面像素表示。</p></details>
<h3>用前两遍校距，拿后三遍检验</h3>
<p>从前两遍取“车过、过了、了白、驶向、向路”的墨迹间距，并分别测了“线，慢”中逗号的左右留白。用相同字样再写，后三遍的 36 组相邻字中心距平均绝对误差从 {before['center_mae']:.2f} 降到 {after['center_mae']:.2f} 像素，墨迹边缘间隙误差从 {before['edge_mae']:.2f} 降到 {after['edge_mae']:.2f} 像素。整行从 {before['layout']['width']} 增至 {after['layout']['width']} 像素，后三遍分别为 379、380、385 像素。本次检验覆盖同一张纸上的同一句。校距后的版本仍将两个“慢”写得过于相似，后半句也偏低。</p>
<details class="compact" id="fourth_photo"><summary>看照片中的五行和“小车”的分割</summary>
<figure class="compact"><img style="max-width:650px" class="wide" src="{url(LAB/'five-as-photographed.png')}" alt="从收到的照片直接截出的左下五行"><figcaption>原照局部。相邻几遍的“慢慢”和逗号右侧的空白都可直接对照。</figcaption></figure>
<figure class="compact"><img class="wide" src="{url(LAB/'edge-review.png')}" alt="五行中行首小车过和后半句慢慢驶向的原始墨迹及逐字分色"><figcaption>左边看“小车过”，右边看“慢慢驶向”。每组先显示纸面原样，再用颜色标出各字的归属，可以逐行核对“小”的右点和“车”的长横。</figcaption></figure></details>
<details class="compact"><summary>看第五轮收图前封存的试写</summary><p>“小车驶过了白线，慢慢停在路灯旁”。这里的“驶过”连写，后面跟着“了”。逗号比上一句晚一个字。</p><figure class="compact"><img class="detail" src="{url(LAB.parent/'round5-blind'/'preview.png')}" alt="第五轮收图前已固定的信纸试写局部"></figure></details></section>"""


if __name__=="__main__":
    figure()
