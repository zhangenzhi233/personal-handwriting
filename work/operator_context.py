"""Use the old handwritten equations for spacing; test the first two grid specimens on the other three."""
import json
from statistics import mean, median

import cv2
import numpy as np
from PIL import Image, ImageDraw

from experiment import bound_mask, shape_mask
from generate_text import current_profile, load_assets
from ink_samples import OLD, attenuation, crop_ink, image_for
from operator_study import LAB, SIGNS, distance, outline, save_json
from paper_render import mask_data
from round2_figures import font
from round2_freeze import sha
from round3_score import ink_box, load_trace
from symbol_prediction import read_mask

# Native source boxes for neighbouring numeral, operator and numeral. The two photographs
# of notes have printed rulings. End boxes just above the nearest ruling to exclude it.
TRIPLES=[
    (3,"0.4×0.5=0.2","4×0",[(487,1253,514,1298),(514,1253,540,1298),(542,1261,559,1296)]),
    (3,"0.4×0.5=0.2","5=0",[(559,1262,586,1297),(588,1258,617,1298),(618,1260,648,1298)]),
    (3,"0.5+0.4−0.2=0.7","5+0",[(640,1397,673,1443),(674,1397,704,1443),(709,1401,734,1442)]),
    (3,"0.5+0.4−0.2=0.7","2=0",[(839,1397,862,1442),(864,1397,889,1442),(895,1397,923,1442)]),
]


def numeric_context():
    bank=load_assets(current_profile(5))["bank"]
    heights=[bound_mask(a)[3]-bound_mask(a)[1] for d in "0123456789" for a in map(read_mask,bank[d])]
    ref=median(heights)
    fields={page:attenuation(Image.open(OLD/f"prob-{page}.png")) for page in {t[0] for t in TRIPLES}}
    records=[]; board=Image.new("RGB",(700,64*len(TRIPLES)+8),"white"); draw=ImageDraw.Draw(board)
    for i,(page,line,triple,crops) in enumerate(TRIPLES):
        boxes=[]
        draw.text((8,i*64+12),triple,font=font(23),fill="#244337")
        for j,(ch,rect) in enumerate(zip(triple,crops)):
            a,box=crop_ink(fields[page],rect)
            if ch.isdigit():
                n,labels,stats,_=cv2.connectedComponentsWithStats(shape_mask(a),8)
                if n>2:
                    main=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
                    support=cv2.dilate(np.uint8(labels==main),np.ones((3,3),np.uint8))
                    a=a*support
            boxes.append(ink_box((ch,a,box)))
            board.paste(image_for(a), (120+j*75,i*64+8))
        left,op,right=boxes
        h=((left[3]-left[1])+(right[3]-right[1]))/2
        axis=((left[3]+right[3])-(op[1]+op[3]))/(2*h)
        gaps=[(op[0]-left[2])/h,(right[0]-op[2])/h]
        assert min(gaps)>=0 and max(gaps)<1.25 and .05<axis<1, (triple,boxes,gaps,axis)
        records.append(dict(page=f"prob-{page}.png",equation=line,triple=triple,crops=crops,boxes=boxes,
                            gaps_per_digit_height=gaps,axis_from_digit_bottom=axis))
    board.save(LAB/"context-crops.png")
    related={"±":"+","≠":"=","÷":"×"}
    rules={}
    for ch in SIGNS:
        src=related.get(ch,ch)
        obs=[r for r in records if r["triple"][1]==src]
        rules[ch]=dict(left=round(ref*median(r["gaps_per_digit_height"][0] for r in obs)),
                       right=round(ref*median(r["gaps_per_digit_height"][1] for r in obs)),
                       axis=round(ref*median(r["axis_from_digit_bottom"] for r in obs)),
                       reference=src)
    return dict(digit_height=ref,rules=rules,records=records)


def calibrate():
    verified=json.loads((LAB/"blind.json").read_text(encoding="utf8"))
    obs=load_trace(LAB/"observed.npz")
    context=numeric_context()
    first=[]; after=[]; metrics={}
    bank={}; bottom={}
    for j,ch in enumerate(SIGNS):
        row=obs[5*j:5*j+5]
        assert all(c==ch for c,_,_ in row)
        shapes=[outline(a) for _,a,_ in row]
        # Average over both possible training variants. The holdout never selects its closest template.
        new=[mean(distance(s,t) for s in shapes[:2]) for t in shapes[2:]]
        old=verified["signs"][ch]["outline"][2:]
        first.extend(old);after.extend(new)
        metrics[ch]=dict(before=old,after=new)
    evaluation=dict(fit_columns=[1,2],test_columns=[3,4,5],count=len(first),
                    old_mean=mean(first),fit_mean=mean(after),by_sign=metrics,
                    blind_sha256=sha(LAB/"blind.json"))
    save_json(LAB/"holdout.json",evaluation,keep=True)
    # After the independent measurement, all five real forms can be used for future equations.
    for j,ch in enumerate(SIGNS):
        masks=[v[1] for v in obs[5*j:5*j+5]]
        bank[ch]=[mask_data(a) for a in masks]
        axis=context["rules"][ch]["axis"]
        bottom[ch]=[round(a.shape[0]-(bound_mask(a)[1]+bound_mask(a)[3])/2-axis) for a in masks]
    save_json(LAB/"context.json",context)
    save_json(LAB/"operators.json",dict(bank=bank,bottom=bottom,rules=context["rules"],
              source_photo_sha256=verified["photo_sha256"],holdout_sha256=sha(LAB/"holdout.json")))
    print("held",len(first),evaluation["old_mean"],evaluation["fit_mean"])
    print("contexts",context["rules"])

if __name__=="__main__":calibrate()
