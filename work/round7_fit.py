"""Publish reviewed prose exemplars and first-two-row calibrations."""
from collections import defaultdict
import json
from math import floor

import numpy as np

from paper_render import mask_data
from probe_styles import thin
from review_glyphs import mask
from round2_freeze import sha
from round7_study import LAB,COMMA,TEXT,layout,rows
from operator_study import save_json
from write_chinese import sample_view
from handwriting_context import context,pair_context

# Sheet order and specimen ids are fixed in review-choices.json. The contact
# sheets were read against those ids; do not promote later, unreviewed candidates.
REJECT=[
 {14,25,26,126,137,138,139,140,141,157,173,179,180,181,182,196,198,223,246,247,298,299,300,308,310,319},
 {12,14,20,21,24,47,63,65,73,74,76,77,78,79,80,96,110,112,122,127,151,159,171}]
FALLBACK={2,3,4,6,7,8,9,13,14,17,18,19,20,25,26,27,28,29,30,31,33,34,37,38,43,45,50,51,54,55,59,61,62,63,64,65,66,67,68,69,71,74,76,77,78,80,81,82,83,84,85,91,93,94,95,96,97,99,102,103,104,106,107,108,113,119,121,122,124,125,127,128,129,130,131}


def read(name):
    return json.loads((LAB/name).read_text(encoding="utf8"))


def style_view(a):
    return 1-thin(sample_view(a)).astype(np.float32)


def prose():
    assert sha(LAB/"review-choices.json")=="12af19e7cccc436d0987dbe95413fb3bfcd11d94ec792fbe7a33b22de9f623cb"
    choices=read("review-choices.json");raw=read("review-candidates.json")
    cells={v["id"]:v for v in raw};by_char=defaultdict(list);kept={}
    for rank,ids in enumerate(choices):
        for nr,key in enumerate(ids,1):
            v=cells[key];c=v["c"]
            if (rank<2 and nr in REJECT[rank]) or (rank==2 and nr not in FALLBACK):continue
            if c in "―□“”，：" or v["cut"]>2 or v["q"]>=6 or len(by_char[c])>=2:continue
            if v["box"][0]<=0 or v["box"][2]>=1066:continue
            by_char[c].append(v);kept[key]=v
    approved=sorted(kept.values(),key=lambda a:a["id"])
    gaps=defaultdict(list);all_gaps=[]
    for v in approved:
        following=kept.get(f'{v["page"]}-{v["line"]:02}-{v["index"]+2:02}')
        if following:
            left=v["c"];right=following["c"];gap=following["box"][0]-v["box"][2]
            if left.isalnum() and right.isalnum():
                gaps[left+right].append(gap);all_gaps.append(gap)
    assert len(by_char)>270 and len(all_gaps)>120
    bank={c:[v["png"] for v in group] for c,group in by_char.items()}
    bottom={c:[v["offset"] for v in group] for c,group in by_char.items()}
    source=[{k:v[k] for k in ("id","page","line","index","c","box","cut")} for v in approved]
    chars=[c for c,v in by_char.items() if len(v)==2 and c.isalnum()]
    reps=np.stack([[style_view(mask(v)) for v in by_char[c]] for c in chars])
    np.savez_compressed(LAB/"review-refs.npz",chars=np.array(chars),refs=reps)
    save_json(LAB/"review-profile.json",dict(bank=bank,bottom=bottom,
              pairs={k:int(np.rint(np.median(v))) for k,v in gaps.items()},normal=all_gaps,
              refs=sha(LAB/"review-refs.npz"),sources=source,inputs=read("inputs.json")))
    print("prose",len(by_char),len(approved),"han",sum('\u4e00'<=c<='\u9fff' for c in by_char),"punc",[c for c in by_char if not c.isalnum()],
        "per page",[sum(v["page"]==i for v in approved) for i in (1,2,3)],"gaps",len(all_gaps),"median",np.median(all_gaps),"2 exemplars",len(chars))


def calibrate():
    original=read("blind.json");assert sha(LAB/"observed.npz")==original["trace"]
    training=rows()[:2];measure=[layout(row) for row in training];seat=TEXT.index("座")
    def pack(i):
        group=[r[i] for r in training]
        return dict(bank=[mask_data(v[1]) for v in group],
                    bottom=[int(np.rint(v[2][3]-m["bases"][int(i>COMMA)])) for v,m in zip(group,measure)])
    seats=pack(seat)
    styles=[]
    for variant in (None,0,1):
        def stat(values):return floor((np.median(values) if variant is None else values[variant])+.5)
        styles.append(dict(gaps={pair_context(TEXT,i):stat([m["gaps"][i-1] for m in measure]) for i in range(1,len(TEXT))},
                   lift={context(TEXT,COMMA):stat([m["lift"] for m in measure])}))
    refs=np.array([[style_view(row[seat][1]) for row in training]])
    np.savez_compressed(LAB/"seat-refs.npz",chars=np.array(["座"]),refs=refs)
    save_json(LAB/"profile.json",dict(training=[1,2],photo=sha(LAB/"observed.npz"),
        seat=seats,contexts={context(TEXT,i):pack(i) for i,c in enumerate(TEXT) if c in "有桥"},
        styles=styles,refs=sha(LAB/"seat-refs.npz")))


if __name__=="__main__":
    calibrate()
    prose()
