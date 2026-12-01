"""Reference labels for the sampler and the printable handwriting sheets."""
from html import escape
from pathlib import Path
from ink_samples import ROOT

GROUPS={
 "常用·中文标点":list("，。！？；：、（）《》【】“”")+["……","——"],
 "英文标点":[",",".","!","?",";",":","'","“","(",")","[","]","{","}","-","/"],
 "网络与代码":["@","#","&","_","/","\\","~","*","|","::","->","=>","!=","==","//","https://"],
 "特殊符号":["%","‰","°","℃","§","№","☆","♡","©","™","★"],
 "数学符号":["+","−","×","÷","±","=","≠","<",">","≤","≥","∞","√","∫","∑","∈","∪","∩","⇒","x₁²"],
 "序号":["①","②","③","⑩","⑴","(1)","（一）","Ⅰ","Ⅱ","Ⅳ","1."],
 "制表线":["─","│","┌","┐","└","┘","├","┤","┬","┴","┼","┌──┐","├──┤","└──┘"],
 "拉丁字母":["A","a","B","b","g","p","x","é","ñ","ü","ā","æ","œ","next"],
 "希腊字母":["Α","α","β","γ","δ","θ","λ","μ","π","σ","φ","ω","Σ","Ω"],
 "俄文字母":["А","а","Б","б","В","в","Д","д","Ж","ж","И","и","Й","й","Ю","ю","Я","я"],
 "日文":["あ","い","き","ぬ","ね","か","が","ぱ","ア","シ","ツ","ソ","ン","ガ","駅","かな"],
 "注音":["ㄅ","ㄆ","ㄇ","ㄈ","ㄉ","ㄧ","ㄨ","ㄩ","ˊ","ˇ","ˋ","˙","ㄇㄚˇ"],
 "部首与偏旁":["亻","扌","氵","忄","阝","辶","艹","讠","钅","纟","礻","衤"],
 "藏文":["ཀ","ཁ","ག","ང","ཀི","ཀུ","རྐ","རྒྱ","བོད","་","།"],
 "颜文字":["(^_^)","T_T","(・∀・)","(╯°□°)╯","¯\\_(ツ)_/¯","ʕ•ᴥ•ʔ"],
}

PAGES=[
 ("标点与日常符号","先挑常用的项目。中文、英文标点各占一行，可以写出你习惯的大小和位置。",
  [("常用·中文标点",["，","、","；","《"]),("英文标点",[",",";","?","!"]),("网络与代码",["@","#","&","_"]),("特殊符号",["℃","☆"])]),
 ("数学、序号与制表线","公式记号按平时做题的写法。制表线的转角、横线按例子连成一组。",
  [("数学符号",["+","±","=","≠","×","÷","≥","∞","√","∫"]),("序号",["③","Ⅳ","（一）"]),("制表线",["┼","┌──┐","└──┘"])]),
 ("拉丁、希腊与俄文字母","三种大写 A 的外形很接近，行内的小字标明文字和编码。带重音的字母连同重音一起写。",
  [("拉丁字母",["A","g","é","ñ"]),("希腊字母",["Α","α","β","μ","Ω"]),("俄文字母",["А","Б","ж","й","Я"])]),
 ("日文、注音与部首","日文保留浊点，注音保留声调。偏旁可以按平时在汉字里所占的宽度来写。",
  [("日文",["あ","が","シ","ツ","ン","駅"]),("注音",["ㄅ","ㄇ","ㄩ","ㄇㄚˇ"]),("部首与偏旁",["亻","扌","氵","辶"])]),
 ("藏文与颜文字","藏文字母上的元音和下加字写在同一格。颜文字整体写一遍，保持你习惯的空隙。",
  [("藏文",["ཀ","ཁ","ཀི","ཀུ","རྐ","རྒྱ","བོད","།"]),("颜文字",["(^_^)","T_T","(・∀・)","(╯°□°)╯","¯\\_(ツ)_/¯","ʕ•ᴥ•ʔ"])])]


def write_sheet():
    css="""@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;color:#203930;font:10pt "Microsoft YaHei",sans-serif}
    section{height:297mm;padding:15mm 15mm 10mm;break-after:page;overflow:hidden}section:last-child{break-after:auto}
    header{border-bottom:1.5pt solid #426452;padding-bottom:3mm}h1{font-size:22pt;margin:0 0 2mm}
    p{margin:1.5mm 0;line-height:1.5}.legend{display:flex;justify-content:space-between;font-size:8.5pt;color:#496255;margin:2mm 0}
    table{table-layout:fixed;width:100%;border-collapse:collapse}th{text-align:left;font-size:8.5pt;height:7mm;color:#536258}
    th:first-child{width:51mm}td{height:14mm;border-bottom:0.4pt solid #c2ccc4;vertical-align:middle}td+td{border-left:.35pt dashed #cdd7cf}
    .mark{display:block;font:19pt/1.1 "Segoe UI","Segoe UI Symbol","Cambria Math","Yu Gothic","Microsoft YaHei",sans-serif}
    .tib{font-family:"Microsoft Himalaya";font-size:23pt}.kana{font-family:"Yu Gothic","Microsoft YaHei"}small{font:7pt/1.1 "Microsoft YaHei",sans-serif;color:#53665a}
    footer{margin-top:4mm;font-size:8.3pt;color:#4f6458}"""
    parts=[]
    for n,(title,note,groups) in enumerate(PAGES,1):
        rows=[]
        for group,tokens in groups:
            for token in tokens:
                assert token in GROUPS[group]
                kind="tib" if group=="藏文" else "kana" if group=="日文" else ""
                code=f" · U+{ord(token):04X}" if len(token)==1 else ""
                rows.append(f'<tr><td><span class="mark {kind}">{escape(token)}</span><small>{group}{code}</small></td><td></td><td></td><td></td></tr>')
        parts.append(f'<section><header><h1>{title}</h1><p>{note}</p></header><div class="legend"><span>个人笔迹采样 · 每格写一遍</span><span>{n} / {len(PAGES)}</span></div><table><thead><tr><th>参考字形</th><th>第一遍</th><th>第二遍</th><th>第三遍</th></tr></thead><tbody>{"".join(rows)}</tbody></table><footer>可直接在普通纸上按同样顺序写。拍照时保留完整行和标点，也可将照片发回对照。</footer></section>')
    work=ROOT/"symbols"
    (work/"sampler-print.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>多文字与符号亲笔采样表</title><style>'+css+'</style>'+"".join(parts)+'</html>',encoding="utf8")


if __name__=="__main__":write_sheet()
