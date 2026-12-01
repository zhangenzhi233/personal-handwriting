from html import escape
import json
import numpy as np
from PIL import Image,ImageDraw
from paper_render import OUT
from round2_figures import font,assemble,paste_ink
from round3_register import LAB
from round3_prediction import TEXT
from round3_extract import extract
from round3_score import read_original,load_trace,joint

NAME='第三轮五遍亲笔对照.png'
def read(name):return json.loads((LAB/name).read_text(encoding='utf8'))
def n(x):return f'{x:g}'

def figure():
    orig=read_original();rows=extract();new=load_trace(LAB/'calibrated-glyphs.npz')
    blind=read('blind-results.json');adapt=read('adapted-results.json')
    W,H=1080,895
    board=Image.new('RGB',(W,H),'#ffffff');d=ImageDraw.Draw(board)
    dark='#243b32';muted='#52665b';green='#245e46';line='#d3dcd2'
    d.text((34,21),'五遍亲笔与同一版预测',font=font(36),fill=dark)
    d.text((36,76),TEXT,font=font(23),fill=green)
    d.text((37,125),'各行按相同纸面比例排列，宽度取可见深色墨迹。',font=font(17),fill=muted)
    d.text((947,126),'行宽 / px',font=font(17),fill=muted)
    items=[('收图前预测',orig,blind['reference']['width'],'')]
    for k,row in enumerate(rows,1):
        items.append((f'亲笔 · 第{k}遍',row,blind['actual'][str(k)]['width'],'含涂改' if k==1 else ''))
    items.append(('校准后样张',new,adapt['after']['reference']['width'],'取前两遍校准'))
    for i,(label,row,width,sub) in enumerate(items):
        y=163+96*i
        d.line((35,y,1043,y),fill=line,width=1)
        d.text((37,y+(20 if sub else 32)),label,font=font(19),fill=green if i in (0,6) else muted)
        if sub:d.text((39,y+51),sub,font=font(14),fill=muted)
        paste_ink(board,assemble(row),191,y+46,1.65)
        d.text((963,y+30),str(width),font=font(23),fill=dark)
    d.line((35,836,1042,836),fill=line,width=1)
    d.text((38,852),'第三、四遍标点处保留原貌。右列采用校正拍摄角度后的纸面坐标。',font=font(16),fill=muted)
    board.save(OUT/NAME,optimize=True)

def details():
    pred=read_original();rows=extract();new=load_trace(LAB/'calibrated-glyphs.npz')
    from round3_score import ordered
    labels=['原预测','亲笔 1','亲笔 2','亲笔 3','亲笔 4','亲笔 5','校准后']
    drows=[ordered(v) for v in [pred,*rows,new]]
    board=Image.new('RGB',(885,705),'white');d=ImageDraw.Draw(board)
    for x,txt in [(29,'写法'),(132,'小车'),(336,'慢慢'),(554,'驶过'),(782,'灯')]:
        d.text((x,18),txt,font=font(22),fill='#2f563e')
    for i,(row,lab) in enumerate(zip(drows,labels)):
        yy=59+i*89;d.line((25,yy,858,yy),fill='#d5ded4')
        d.text((28,yy+31),lab,font=font(17),fill='#466153')
        for xs,ii in [(136,(0,1)),(316,(2,3)),(525,(4,5)),(779,(12,))]:
            ink,_=joint([row[j] for j in ii])
            paste_ink(board,ink,xs,yy+44,1.86)
    board.save(LAB/'character-details.png',optimize=True)

def html(url):
    b=read('blind-results.json');v=read('adapted-results.json');a=v['after'];old=v['before']
    pairs=b['pairs'];group=b['shape'];human=b['human_mean_same_position']
    def stats(vals):
        low,high=min(vals),max(vals)
        return n(low) if low==high else n(low)+'–'+n(high)
    def bounds(ref):return stats([ref['min'],ref['max']])
    def width_row(q,k):return q['actual'][str(k)]['width']
    rows=[]
    for key,p in pairs.items():
        pred=p['prediction'];r=p['observed'];nextp=a['pairs'][key]['prediction']
        rows.append(f"<tr><td>{escape(p['text'])}</td><td>{len(p['rows'])}</td><td>{n(pred['edge'])} / {bounds(r['edge'])}</td>"
                    f"<td>{n(pred['center'])} / {bounds(r['center'])}</td><td>{pred['center_h']:.2f} / {r['center_h']['min']:.2f}–{r['center_h']['max']:.2f}</td><td>{n(nextp['center'])}</td></tr>")
    block=''.join(rows)
    shape_rows=[]
    for key,item in b['shape_by_position'].items():
        idx=int(key);ch=TEXT[idx]
        if idx in (2,3):ch+=('（前）' if idx==2 else '（后）')
        shape_rows.append(f"<tr><td>{ch}</td><td>{item['count']}</td><td>{item['mean']:.2f}%</td><td>{b['human_by_position'][key]['mean']:.2f}%</td></tr>")
    return f"""<section class="area" id="third"><h2>第三轮 · 五遍亲笔与预先保存的样张</h2>
<p>收图前已固定“小车慢慢驶过白线，停在路灯旁”的整页预测。五遍全部用于核对这一版。下图最后一行随后只用前两遍校准，第三至第五遍另作同页检验。</p>
<figure class="compact"><img class="wide" src="{url(OUT/NAME)}" alt="同一尺度下的原预测、五遍亲笔以及用前两遍校准后的试写"></figure>
<h3>两个“慢”排得太近，“驶过”拉得太开</h3>
<p>原预测中，两个“慢”取到同一个字样，中心距 33 像素。你的五遍在 38–42 像素之间，同一行两个“慢”的轮廓差为 {min(b['slow_vs_slow']):.2f}%–{max(b['slow_vs_slow']):.2f}% 字高。原预测把“驶过”写到了 {b['reference']['drive_past_span']} 像素宽，你的五遍为 {stats([r['drive_past_span'] for r in b['actual'].values()])} 像素，两个字的墨迹五次都相接。</p>
<p>行首“小车”的深色墨迹横向间隙为 1–4 像素，原预测的两个字框横向重叠 5 像素。逗号边缘清楚的第 1、2、5 遍，“线”到逗号的间隙依次为 0、3、4 像素，逗号到“停”为 18、10、9 像素。原预测分别留了 7 和 11 像素。</p>
<details class="compact"><summary>看“小车”“慢慢”“驶过”和“灯”的五遍原样</summary><img class="wide" src="{url(LAB/'character-details.png')}" alt="四组局部按相同比例对齐，包含原预测、五个真人字样和校准后结果"></details>
<h3>字形与字距分别衡量</h3><p>五行共 65 个汉字位置，63 处可单独判读。原预测的平均轮廓偏差为字高的 {group['mean']:.2f}%，你在相同字位的各遍之间平均为 {human:.2f}%。偏差最大的是“灯”，原预测为 {b['shape_by_position']['12']['mean']:.2f}%，亲笔各遍之间为 {b['human_by_position']['12']['mean']:.2f}%。整行宽度从原预测的 432 像素，落到你无涂改四遍的 {stats([width_row(b,k) for k in (2,3,4,5)])} 像素。</p>
<p class="notes">第一遍保留涂改和随后写清的“驶”，涂改跨过的字距不参与统计。第三遍标点位置与“停”的撇相连，第四遍与“线”的收笔相连。这两处邻字只计入整行呈现，不单计轮廓及受影响的间距。汉字轮廓按 47 像素等高、居中，保留宽高比。字距和行宽在同一纸面尺度上测量，单位是纸面像素，约 1 像素的差别会受墨迹边缘判定影响。</p>
<details class="compact"><summary>逐字轮廓与全部相邻字距</summary><div class="tbl"><table><thead><tr><th>字位</th><th>可用遍数</th><th>原预测轮廓偏差</th><th>亲笔各遍间</th></tr></thead><tbody>{''.join(shape_rows)}</tbody></table></div>
<div class="tbl"><table><thead><tr><th>相邻字</th><th>遍数</th><th>边缘间隙<br>原预测 / 亲笔</th><th>中心距<br>原预测 / 亲笔</th><th>中心距 ÷ 行内字高中位数<br>原预测 / 亲笔</th><th>校准后中心距</th></tr></thead><tbody>{block}</tbody></table></div>
<p class="notes">边缘间隙的负值表示两个字的墨迹外框在横向相叠。中心距使用两字外框中心的横向距离，归一化一列以该行汉字高度的中位数为单位。亲笔栏给出可判读各遍的范围。</p></details>
<h3>用前两遍校准后的结果</h3><p>相邻重复字选用不同写法。“驶过”保留同一遍里的相对位置和接笔，行首“小车”使用行首实测间距。只比较未参与校准的后三遍，平均单字轮廓偏差由 {old['shape']['mean']:.2f}% 降至 {a['shape']['mean']:.2f}%，相邻字中心距的平均绝对误差由 {old['center_mae']['mean']:.2f} 降至 {a['center_mae']['mean']:.2f} 像素。校准后这版整行宽 {a['reference']['width']} 像素。此处检验的是同纸、同句的另三遍。</p></section>"""

if __name__=='__main__':figure();details()
