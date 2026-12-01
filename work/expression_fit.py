"""Fit contextual glyphs, their vertical positions and optical gaps using two repetitions per expression."""
from collections import defaultdict
from statistics import median
import json
import numpy as np

from experiment import bound_mask
from expression_extract import LAB, LINES, readings
from expression_measure import SIGNS, layout
from extended_ink import expression_roles
from operator_study import save_json
from paper_render import mask_data
from round2_freeze import sha


def row_baseline(row):
    b=np.asarray([layout_box(v) for v in row])
    x,y=((b[:,:2]+b[:,2:])/2).T
    digits=[i for i,v in enumerate(row) if v[0].isdigit()]
    slopes=[(y[j]-y[i])/(x[j]-x[i]) for j in digits for i in digits
            if x[j]-x[i]>.30*(x[-1]-x[0])]
    return float(median(slopes))


def layout_box(item):
    _,a,(x,y,_,_)=item
    l,t,r,b=bound_mask(a)
    return [x+l,y+t,x+r,y+b]


def fit():
    if not (LAB/"blind.json").is_file():raise RuntimeError("先完成收图前预测的盲比。")
    groups=[r[:2] for r in readings()]
    slopes=[row_baseline(r) for group in groups for r in group]
    slope=median(slopes)
    banks=defaultdict(list);bottoms=defaultdict(list)
    before=defaultdict(lambda:[[],[]]); after=defaultdict(lambda:[[],[]])
    baseline_spans=[]
    for text,group in zip(LINES,groups):
        roles=expression_roles(list(text))
        for j,row in enumerate(group):
            info=layout(row); boxes=np.array(info["boxes"]);x=(boxes[:,0]+boxes[:,2])/2
            projected=slope*(x-x[0])
            digit_idxs=[i for i,c in enumerate(text) if c.isdigit()]
            base=median([boxes[i,3]-projected[i] for i in digit_idxs])
            baseline_spans.append(info["width"])
            for i,(ch,mask,(_,_,_,b)) in enumerate(row):
                role=roles[i]
                banks[role].append(mask_data(mask))
                bottoms[role].append(round(b-base-projected[i]))
                if ch in SIGNS or ch==")":
                    if i and (text[i-1].isdigit() or text[i-1]==")"):before[role][j].append(info["gaps"][i-1])
                if ch in SIGNS or ch=="(":
                    if i<len(text)-1 and (text[i+1].isdigit() or text[i+1]=="("):after[role][j].append(info["gaps"][i])
    def styles(sets):
        result={}
        for role,(first,second) in sets.items():
            a,b=median(first),median(second)
            result[role]=[round(a),round((a+b)/2),round(b)]
        return result
    profile=dict(bank=dict(banks),bottom=dict(bottoms),before=styles(before),after=styles(after),
                 slope=slope,span=max(baseline_spans),training_repetitions=[1,2],
                 training_count=sum(map(len,banks.values())),blind_sha256=sha(LAB/"blind.json"))
    assert profile["training_count"]==36
    save_json(LAB/"profile.json",profile)
    print("slope",slopes,slope,"before",profile["before"],"after",profile["after"])


if __name__=="__main__":fit()
