"""Compare the photographed probability clauses with the sealed, comma-bearing prediction."""
from itertools import combinations
import json
from shutil import copyfile

import cv2
import numpy as np
from PIL import Image

from division_measure import paper_coordinates
from expression_measure import save_score
from generate_text import one_page
from ink_samples import FILES, OLD, ROOT, attenuation, clean
from operator_study import distance, outline
from percent_measure import nearby_strokes, owners
from percent_sum_measure import LAB as PREVIOUS, PHOTO as PREVIOUS_PHOTO
from percent_sum_result import NEXT_DIR as BLIND, NEXT_SEED as SEED, NEXT_TEXT as PROMPT, freeze_next
from round2_freeze import dump_trace, sha
from round3_score import load_trace
from set_measure import layout, split_sheet

LAB=ROOT/"symbols"/"probability-percent-study"
PHOTO=OLD/"probability-percent-writing.jpg"
SOURCE = FILES / "probability-percent-writing.jpg"
DIGEST="4de1c81a1c23b5a1f5af89abbe6db6dcc8bcb0e984f30e4d1be130df927a87ca"
ACTUAL_TEXT="P(A)=50% P(B)=25%"
UNITS=("P(A)","=","50","%","P(B)","=","25","%")
FEATURES=[(81,89,539,214),(76,243,254,492),(316,249,500,476),
          (545,254,823,458),(64,1569,445,1617),(838,1533,1190,1577)]
RULERS=((73,220,1163,274),(69,1571,1175,1537))
# Original-camera stroke centers. A complete P(...) and a complete numeral pair
# are each one unit; each of the percent sign's three marks has its own anchor.
ANCHORS=[
    [[(92,757),(114,760),(138,760)],[(159,751),(162,759)],[(182,753),(199,751)],[(219,738),(217,755),(220,764)],
     [(272,745),(286,749),(301,748),(316,748)],[(335,742),(336,750)],[(363,746),(378,749)],[(399,736),(397,754),(399,757)]],
    [[(93,806),(122,807)],[(162,795),(168,802)],[(186,797),(204,793)],[(225,783),(221,797),(222,807)],
     [(274,785),(265,794),(297,793),(319,792)],[(338,785),(338,792)],[(370,788)],[(396,776),(393,789),(395,798)]],
    [[(94,848),(112,849),(134,847)],[(164,837),(165,844)],[(185,839),(201,838)],[(219,827),(215,845),(219,850)],
     [(267,833),(285,834),(305,831),(321,832)],[(338,827),(338,833)],[(372,828)],[(395,815),(394,830),(393,843)]],
    [[(92,887),(121,889),(144,886)],[(168,880),(168,887)],[(196,883)],[(225,870),(220,887),(222,894)],
     [(267,872),(283,878),(304,876),(325,872)],[(348,864),(346,874)],[(378,868)],[(408,853),(405,867),(406,876)]],
    [[(92,930),(127,928)],[(165,920),(168,927)],[(196,925)],[(223,909),(220,926),(221,934)],
     [(267,917),(286,916),(311,913)],[(343,903),(344,912)],[(376,906)],[(403,893),(402,909),(404,916)]],
]


def verify_prior():
    fixed=freeze_next()
    for name,digest in fixed["inputs"].items():
        assert any(p.is_file() and sha(p)==digest for p in (ROOT/name,BLIND/"source"/name)),name
    return fixed


def read_photo():
    LAB.mkdir(exist_ok=True)
    if not PHOTO.is_file():copyfile(SOURCE,PHOTO)
    assert sha(PHOTO)==sha(SOURCE)==DIGEST
    photo=Image.open(PHOTO).convert("RGB")
    detail=photo.crop((71,722,427,956))
    detail.resize((detail.width*3,detail.height*3),Image.Resampling.LANCZOS).save(LAB/"native-zoom.png")
    original=Image.open(OLD/"expressions-writing.jpg").convert("RGB")
    m,reg=paper_coordinates(original,photo,current=FEATURES,near_box=(130,410,312,524),
                            new_rules=RULERS,check_x=(86,420),adjust_to_rulers=False)
    points=[(x,y) for x in (104,146,190,227,280) for y in (553,600,641,684,730)]
    points.extend((x,y) for x in (371,417,476,539) for y in (536,578,614,652,681))
    reg["neighbor_writing"]=nearby_strokes(photo,np.array(reg["transform"]),previous_photo=PREVIOUS_PHOTO,
                                          previous_lab=PREVIOUS,points=points)
    assert .97<reg["neighbor_writing"]["median_scale_ratio"]<1.03
    flat=Image.fromarray(cv2.remap(np.asarray(photo),m,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE))
    mx,my=m.transpose(2,0,1)
    roi=(mx>=76)&(mx<=425)&(my>=725)&(my<=957)
    yy,xx=np.where(roi);x0,y0=xx.min(),yy.min();win=np.s_[y0:yy.max()+1,x0:xx.max()+1]
    x,y=mx[win],my[win];raw=np.where(roi[win],attenuation(flat)[win],0);ink=clean(raw)
    def split(threshold):
        assignment=owners(ink,x,y,threshold,ANCHORS)
        # Row 2: the lower stroke of the first equals runs directly into the 5.
        # Partition once for reporting; the renderer retains the entire suffix as one image.
        contact=(x>152)&(x<198)&(y>=779)&(y<815)
        return np.where(contact,np.where(x<177,10,11),assignment)
    label=split(.32);alt=split(.40);core=ink>.45
    reg["disagreement_core_fraction"]=float(np.mean(label[core]!=alt[core]))
    assert reg["disagreement_core_fraction"]<.003,reg["disagreement_core_fraction"]
    # The five observed separations include a common strip of unmarked paper.
    strip=np.asarray(attenuation(photo))[728:951,237:253]
    reg["separator_strip"]={"native_bounds":[237,728,253,951],"darkest_attenuation":float(strip.max()),
                            "pixels_above_point12":int((strip>.12).sum())}
    def one_line(a,band,px,py,row,_):
        start=row*len(UNITS);pick=(label>start)&(label<=start+len(UNITS))
        return np.where(pick,ink,0),np.where(pick,label-start,0)
    field=(raw,x,y,[725,779,820,860,901,957],int(x0),int(y0),reg)
    centers=[[np.median([p[0] for p in group]) for group in row] for row in ANCHORS]
    return split_sheet(field,centers,UNITS,LAB,DIGEST,"概率记号、两个等号、数字和百分号",one_line,wide_tokens={"P(A)","P(B)"})


def readings(row,relative=.42):
    base=layout(row,relative)
    commas=[i for i,(c,_,_) in enumerate(row) if c=="，"]
    assert len(commas)<=1
    body=[z for z in row if z[0]!="，"]
    assert tuple(r[0] for r in body) in (UNITS,UNITS[4:]+UNITS[:4])
    info=layout(body,relative);b=np.asarray(info["boxes"]);cx,cy=((b[:,:2]+b[:,2:])/2).T
    axes=[float(np.interp(cx[i],cx[[i-1,i+1]],cy[[i-1,i+1]])-cy[i]) for i in (1,5)]
    info.update(comma=bool(commas),comma_gaps=(base["gaps"][3:5] if commas else None),
                comma_height=(base["heights"][4] if commas else None),between=info["gaps"][3],
                inside=[info["gaps"][i] for i in (0,1,2,4,5,6)],operator_gaps=[info["gaps"][i] for i in (0,1,4,5)],
                notation_width=[int(b[i,2]-b[i,0]) for i in (0,4)],notation_height=[int(b[i,3]-b[i,1]) for i in (0,4)],
                axes=axes,relative_right_base=int(b[6,3]-b[2,3]))
    return info


def score(pred,rows):
    baseline=readings(pred);actual=[readings(line) for line in rows]
    errors={k:float(np.mean([np.abs(np.array(baseline[k])-v[k]) for v in actual])) for k in
            ("width","gaps","inside","operator_gaps","between","axes","notation_width","notation_height","relative_right_base")}
    def word_outlines(r):return [outline(a) for c,a,_ in r if c in ("P(A)","P(B)")]
    words=word_outlines(pred);references=[word_outlines(r) for r in rows]
    errors["notation_contour"]=float(np.mean([[distance(a,b) for a,b in zip(words,line)] for line in references]))
    errors["human_notation_contour"]=float(np.mean([[distance(a,b) for a,b in zip(s,t)] for s,t in combinations(references,2)]))
    return dict(pred=baseline,real=actual,errors=errors)


def main():
    cv2.setNumThreads(2);sealed=verify_prior();rows,reg=read_photo()
    before=load_trace(BLIND/"glyphs.npz")
    control=[];one_page(ACTUAL_TEXT,SEED,LAB/"v12-space.png",trace=control,revision=12,paper_name="operators")
    assert tuple(x[0] for x in control)==UNITS
    dump_trace(LAB/"control.npz",control)
    blind=dict(original=sealed["full"],photo_sha256=DIGEST,observed=sha(LAB/"observed.npz"),original_text=PROMPT,
               transcribed_text=ACTUAL_TEXT,pre=score(before,rows),control=score(control,rows),
               thresholds={str(t):[readings(row,t) for row in rows] for t in (.34,.50)})
    save_score(LAB/"blind.json",blind)
    print("registration",reg["nearby"],reg["neighbor_writing"],reg["separator_strip"])
    for k in ("between","inside","axes","notation_width","notation_height","relative_right_base","width"):
        print(k,blind["pre"]["pred"][k],blind["control"]["pred"][k],[r[k] for r in blind["pre"]["real"]])


if __name__=="__main__":main()
