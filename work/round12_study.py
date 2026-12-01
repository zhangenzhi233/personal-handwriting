"""Compare the sealed 间 and the transferred 问 on the five new lower-left lines."""
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image

from experiment import bound_mask, outline_pair, shape_mask
from ink_samples import OLD, ROOT
from operator_study import save_json
from review_pages import PITCH, detect
from round2_freeze import sha
from round3_score import load_trace
from round8_study import flatten_rules, layout, read
from round9_study import measured_ends
from round11_result import FREEZE, NEXT as TEXT, verify_freeze
from round11_study import align, extract_rows, guides

LAB = ROOT/"round12"
RAW = OLD/"round12-writing.jpg"
FIRST_LINE = 11
BASES = [n*PITCH for n in range(11,16)]
LEFT, EXTENT = 5, 502
ASK, TIME = TEXT.index("问"), TEXT.index("间")
CUTS = (
    (59,87,118,143,156,199,240,274,303,329,346,376,400,437),
    (67,100,136,161,169,207,243,274,306,334,351,379,400,436),
    (65,97,131,158,168,210,243,277,308,337,352,381,401,432),
    (62,95,130,157,169,211,245,280,311,338,353,383,408,443),
    (69,101,136,156,168,207,246,276,306,337,356,383,406,441),
)
# Contacts observed on the source at the photo resolution, including joins at
# the blue rule. Whole-line widths still include these strokes.
CONTACT = {1: ((2,3),(8,9)), 2: ((1,2),(2,3),(4,5)),
           3: ((2,3),(5,6)), 4: ((5,6),), 5: ((7,8),)}


def clear(n,i):
    return all(i not in pair for pair in CONTACT.get(n,()))


def sealed():
    rec = verify_freeze()
    assert rec["sha256"]["page"] == "5a5147033d5e6f73907a3778a41343624146d24d63cd56a56cda2f53e863dd71"
    return rec, load_trace(FREEZE/"glyphs.npz")


def prepare():
    LAB.mkdir(exist_ok=True)
    photo = Image.open(RAW).convert("RGB")
    assert photo.size==(1280,1706)
    geometry = detect(photo,"round12",((95,197,1273,252),(100,1597,1192,1586)))
    tips = measured_ends(photo,geometry)
    flat,_ = flatten_rules(photo,geometry,np.array(tips),17)
    old = ROOT/"round11"
    assert read(old/"registration.json")["photo"] == sha(OLD/"round11-writing.jpg")
    with np.load(old/"ink.npz") as data:
        flat,alpha,alignment = align(flat,data["alpha"],last_old_right=10)
    Image.fromarray(flat).save(LAB/"registered-photo.png")
    np.savez_compressed(LAB/"ink.npz",alpha=alpha)
    blank = alpha[BASES[-1]+14:BASES[-1]+PITCH+10,LEFT:LEFT+EXTENT]
    record = dict(photo=sha(RAW),reference=sha(old/"ink.npz"),geometry=geometry,tips=tips,
                  alignment=alignment,page_lines=list(range(11,16)),blank_core=int((blank>.31).sum()))
    save_json(LAB/"registration.json",record)
    guides(flat,alpha,BASES,LEFT,EXTENT,LAB/"guides.png")
    print("alignment",geometry["ruler_checks"],geometry["ruler_hold_p90_px"],len(alignment["after"]),
          alignment["holdout"],alignment["holdout_p90"],"ratios",np.round(alignment["ratios"],4),"blank",record["blank_core"])


def extract():
    extract_rows(LAB,TEXT,BASES,LEFT,EXTENT,CUTS,(19,475),{})


def observed(n):
    row=load_trace(LAB/f"observed-{n}.npz")
    assert "".join(c for c,_,_ in row)==TEXT
    return row


def day_center(mask):
    """Summarize inner ink through the same central aperture on every 间."""
    l,t,r,b = bound_mask(mask)
    w,h = r-l,b-t
    x0,x1 = round(.29*w),round(.77*w)
    y0,y1 = round(.24*h),round(.84*h)
    ys,xs = np.where(shape_mask(mask)[t+y0:t+y1,l+x0:l+x1])
    assert len(xs)>12
    left,right = int(xs.min())+x0,int(xs.max())+x0+1
    top,bottom = int(ys.min())+y0,int(ys.max())+y0+1
    return dict(width=right-left,height=bottom-top,
                center_x=float((xs.mean()+x0+.5)/w),center_y=float((ys.mean()+y0+.5)/h),
                aperture=[l+x0,t+y0,l+x1,t+y1])


def measure(row,base):
    m=layout(row,base)
    m["day"]=day_center(row[TIME][1])
    return m


def score(pred,lines):
    p=measure(pred,PITCH)
    errors=defaultdict(list)
    for n in lines:
        row=observed(n)
        m=measure(row,BASES[n-1])
        errors["width"].append(abs(p["width"]-m["width"]))
        for i,c in enumerate(TEXT):
            if not clear(n,i):
                continue
            if c not in "，。":
                error=outline_pair(pred[i][1],row[i][1])
                errors["outline"].append(error)
                if i in (ASK,TIME):errors["outline_"+c].append(error)
            if i==TIME:
                for feature,value in m["day"].items():
                    if feature!="aperture":errors["day_"+feature].append(abs(p["day"][feature]-value))
            if i+1<len(TEXT) and clear(n,i+1):
                error=abs(p["gaps"][i]-m["gaps"][i])
                errors["gaps"].append(error)
                if i in (ASK-1,ASK):errors["around_ask_gaps"].append(error)
    return dict(lines=list(lines),prediction=p,mean={k:float(np.mean(v)) for k,v in errors.items()},
                counts={k:len(v) for k,v in errors.items()})


def blind():
    meta,pred=sealed()
    reg=read(LAB/"registration.json")
    assert reg["photo"]==sha(RAW) and reg["blank_core"]<6 and reg["alignment"]["holdout_p90"]<3.5
    actual=[measure(observed(n),BASES[n-1]) for n in range(1,6)]
    assert all(4<=m["widths"][-1]<=16 and 3<=m["heights"][-1]<=14 for m in actual)
    record=dict(text=TEXT,photo=sha(RAW),frozen=meta["sha256"],inputs=len(read(FREEZE/"inputs.json")),
                page_lines=reg["page_lines"],terminal_period=[True]*5,
                traces=[sha(LAB/f"observed-{n}.npz") for n in range(1,6)],
                excluded={str(n):[list(pair) for pair in pairs] for n,pairs in CONTACT.items()},
                registration=sha(LAB/"registration.json"),actual=actual,
                all_five=score(pred,range(1,6)),held=score(pred,(3,4,5)))
    save_json(LAB/"blind.json",record,keep=True)
    return record


if __name__=="__main__":
    cv2.setNumThreads(2)
    prepare()
    extract()
    blind()
