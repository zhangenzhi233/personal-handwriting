"""Measure the five new right-hand lines in the scale of the printed paper."""
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image

from experiment import outline_pair
from ink_samples import OLD, ROOT
from operator_study import save_json
from review_pages import PITCH, detect
from round2_freeze import sha
from round3_score import load_trace
from round8_study import flatten_rules, layout, read
from round9_study import measured_ends
from round11_study import align, extract_rows, guides
from round12_result import FREEZE, NEXT as TEXT, verify_freeze

LAB = ROOT/"round13"
RAW = OLD/"round13-writing.jpg"
BASES = [n*PITCH for n in range(11,16)]
LEFT,EXTENT = 510,537
CUTS = (
    (56,84,105,132,169,207,224,264,282,311,342,373,411,440,473),
    (60,89,104,135,171,208,224,265,289,321,350,378,416,446,476),
    (60,92,109,138,173,206,221,263,287,321,351,382,420,452,483),
    (62,92,110,142,176,212,224,259,281,317,347,381,423,455,489),
    (66,94,114,146,183,214,223,259,281,314,346,379,425,459,493),
)
# Adjacent dark strokes that touch or fade into the same stroke on the
# photographed blue rule. Their common extent can still be measured.
CONTACT = {1:((7,8),(8,9),(12,13)),2:((8,9),),3:((8,9),),
           4:((7,8),(8,9)),5:((7,8),)}


def clear(n,i):
    return all(i not in pair for pair in CONTACT[n])


def sealed():
    rec=verify_freeze()
    assert rec["sha256"]["page"]=="44b2fa9165ed33e29405d95a536ce7b4918a5a134dab5162570ed612011a6150"
    return rec,load_trace(FREEZE/"glyphs.npz")


def prepare():
    LAB.mkdir(exist_ok=True)
    photo=Image.open(RAW).convert("RGB")
    geometry=detect(photo,"round13",((70,174,1268,239),(65,1632,1199,1605)))
    tips=measured_ends(photo,geometry)
    flat,_=flatten_rules(photo,geometry,np.array(tips),17)
    old=ROOT/"round12"
    assert read(old/"registration.json")["photo"]==sha(OLD/"round12-writing.jpg")
    with np.load(old/"ink.npz") as ref:
        flat,alpha,registration=align(flat,ref["alpha"],last_old_right=10,last_line=15)
    Image.fromarray(flat).save(LAB/"registered-photo.png")
    np.savez_compressed(LAB/"ink.npz",alpha=alpha)
    blank=alpha[BASES[-1]+14:BASES[-1]+PITCH+10,LEFT:LEFT+EXTENT]
    record=dict(photo=sha(RAW),reference=sha(old/"ink.npz"),geometry=geometry,tips=tips,
                alignment=registration,paper_lines=list(range(11,16)),blank_core=int((blank>.31).sum()))
    save_json(LAB/"registration.json",record)
    guides(flat,alpha,BASES,LEFT,EXTENT,LAB/"guides.png")
    print("map",geometry["ruler_checks"],geometry["ruler_hold_p90_px"],registration["holdout"],
          registration["holdout_p90"],registration["old_right_p90"],record["blank_core"])


def observed(n):
    row=load_trace(LAB/f"observed-{n}.npz")
    assert "".join(c for c,_,_ in row)==TEXT
    return row


def extract():
    extract_rows(LAB,TEXT,BASES,LEFT,EXTENT,CUTS,(18,520),{})


def measure(row,base):
    m=layout(row,base)
    boxes=m["boxes"]
    m["ink_sum"]=sum(m["widths"])
    m["space_sum"]=sum(m["gaps"])
    assert m["width"]==m["ink_sum"]+m["space_sum"]
    m["opening"]=boxes[5][2]-boxes[0][0]
    m["pause"]=boxes[7][0]-boxes[5][2]
    m["friends"]=boxes[10][2]-boxes[7][0]
    m["ending"]=boxes[14][2]-boxes[11][0]
    return m


def score(pred,lines):
    p=measure(pred,PITCH)
    errors=defaultdict(list)
    for n in lines:
        row=observed(n)
        m=measure(row,BASES[n-1])
        for key in ("width","ink_sum","space_sum","opening","pause","friends","ending"):
            errors[key].append(abs(m[key]-p[key]))
        for i,c in enumerate(TEXT):
            if clear(n,i) and c not in "，。":
                errors["outline"].append(outline_pair(pred[i][1],row[i][1]))
            if i and clear(n,i-1) and clear(n,i):
                errors["gaps"].append(abs(m["gaps"][i-1]-p["gaps"][i-1]))
                errors["centers"].append(abs(m["centers"][i-1]-p["centers"][i-1]))
    return dict(lines=list(lines),prediction=p,mean={key:float(np.mean(vals)) for key,vals in errors.items()},
                counts={key:len(vals) for key,vals in errors.items()})


def blind():
    meta,pred=sealed()
    registration=read(LAB/"registration.json")
    assert registration["photo"]==sha(RAW) and registration["blank_core"]<6
    assert registration["alignment"]["holdout_p90"]<3.5
    actual=[measure(observed(n),BASES[n-1]) for n in range(1,6)]
    assert all(4<=m["widths"][-1]<=16 and 3<=m["heights"][-1]<=15 for m in actual)
    record=dict(text=TEXT,photo=sha(RAW),frozen=meta["sha256"],inputs=len(read(FREEZE/"inputs.json")),
                traces=[sha(LAB/f"observed-{n}.npz") for n in range(1,6)],
                registration=sha(LAB/"registration.json"),actual=actual,held=score(pred,(3,4,5)),
                touching={str(n):[list(pair) for pair in pairs] for n,pairs in CONTACT.items()})
    save_json(LAB/"blind.json",record,keep=True)
    return record


if __name__=="__main__":
    cv2.setNumThreads(2)
    prepare()
    extract()
    blind()
