"""Read only the five newly added B-first rows and compare them to the saved A/B swap."""
from shutil import copyfile

import cv2
import numpy as np
from PIL import Image

from division_measure import paper_coordinates
from expression_measure import save_score
from generate_text import one_page
from ink_samples import FILES, OLD, ROOT, attenuation, clean
from percent_measure import nearby_strokes, owners
from probability_measure import LAB as PREVIOUS, PHOTO as PREVIOUS_PHOTO, UNITS as A_FIRST, readings, score
from probability_result import NEXT_DIR as BLIND, NEXT_SEED as SEED, NEXT_TEXT as PROMPT, freeze_next
from round2_freeze import dump_trace, sha
from round3_score import load_trace
from set_measure import split_sheet

LAB=ROOT/"symbols"/"reversed-probability-study"
SOURCE = FILES / "reversed-probability-writing.jpg"
PHOTO=OLD/"reversed-probability-writing.jpg"
DIGEST="92cd3c6845c87d07ce52f3dad8979478e5b1ea1f4738494769b8994f52855142"
ACTUAL_TEXT="P(B)=25% P(A)=50%"
UNITS=A_FIRST[4:]+A_FIRST[:4]
FEATURES=[(57,93,525,229),(59,263,243,512),(304,265,493,494),(535,262,816,474),
          (40,1610,450,1667),(850,1576,1201,1631)]
RULERS=((55,239,1164,282),(54,1618,1170,1574))
# Centers of the pen marks in camera coordinates. An anchor identifies an
# intact component; its whole contour, including faint edges, travels with it.
ANCHORS=[
    [[(498,750),(511,752),(532,752),(548,750)],[(570,741),(570,751)],[(587,746),(600,746)],[(620,730),(618,746),(621,754)],
     [(669,736),(692,740),(713,741)],[(730,733),(730,741)],[(747,739),(763,739)],[(782,727),(778,746),(781,748)]],
    [[(498,791),(511,793),(531,792),(549,790)],[(568,783),(569,791)],[(595,786)],[(622,774),(619,786),(621,794)],
     [(689,777),(714,776)],[(735,771),(734,779)],[(750,777),(765,776)],[(790,763),(784,779),(783,782)]],
    [[(499,828),(515,827),(536,826),(553,825)],[(569,820),(571,826)],[(595,820)],[(619,809),(617,822),(617,830)],
     [(689,815),(719,814)],[(736,807),(740,814)],[(758,810),(772,810)],[(789,798),(789,805),(788,818)]],
    [[(497,865),(512,865),(533,863),(551,862)],[(573,855),(572,863)],[(593,859)],[(616,845),(614,861),(610,867)],
     [(690,852),(714,850)],[(739,844),(738,853)],[(760,849),(777,848)],[(795,836),(793,844),(793,855)]],
    [[(492,905),(507,906),(527,907)],[(558,897),(557,905)],[(581,899)],[(608,885),(604,903),(604,910)],
     [(671,888),(693,892),(713,890)],[(735,882),(736,889)],[(761,885)],[(793,871),(789,888),(788,894)]],
]


def verify_prior():
    record=freeze_next()
    for name,digest in record["inputs"].items():
        assert any(p.is_file() and sha(p)==digest for p in (ROOT/name,BLIND/"source"/name)),name
    return record


def read_photo():
    LAB.mkdir(exist_ok=True)
    if not PHOTO.exists():copyfile(SOURCE,PHOTO)
    assert sha(SOURCE)==sha(PHOTO)==DIGEST
    photo=Image.open(PHOTO).convert("RGB");reference=Image.open(OLD/"expressions-writing.jpg").convert("RGB")
    bounds=(468,704,820,937)
    detail=photo.crop(bounds)
    detail.resize((detail.width*3,detail.height*3),Image.Resampling.LANCZOS).save(LAB/"native-zoom.png")
    mapping,reg=paper_coordinates(reference,photo,current=FEATURES,near_box=(580,390,840,505),
        new_rules=RULERS,check_x=(487,808),adjust_to_rulers=False)
    points=[(x,y) for x in (270,331,368,398) for y in (745,790,831,872,916)]
    points.extend((x,y) for x in (420,468,528,571,663,721,801) for y in (498,539,569,606,646))
    reg["neighbor_writing"]=nearby_strokes(photo,np.array(reg["transform"]),
        previous_photo=PREVIOUS_PHOTO,previous_lab=PREVIOUS,points=points)
    assert .97<reg["neighbor_writing"]["median_scale_ratio"]<1.03
    # A common blank strip in the original photo isolates the position of a possible comma.
    strip=attenuation(photo)[714:930,634:657]
    reg["separator_strip"]={"native_bounds":[634,714,657,930],"darkest_attenuation":float(strip.max()),
                           "pixels_above_point12":int((strip>.12).sum())}
    flat=Image.fromarray(cv2.remap(np.asarray(photo),mapping,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE))
    mx,my=mapping.transpose(2,0,1)
    region=(mx>=bounds[0])&(mx<bounds[2])&(my>=bounds[1])&(my<bounds[3])
    yy,xx=np.where(region);x0,y0=xx.min(),yy.min();win=np.s_[y0:yy.max()+1,x0:xx.max()+1]
    x,y=mx[win],my[win];raw=np.where(region[win],attenuation(flat)[win],0);ink=clean(raw)
    assigned=owners(ink,x,y,.32,ANCHORS);alternate=owners(ink,x,y,.40,ANCHORS);core=ink>.45
    reg["disagreement_core_fraction"]=float(np.mean(assigned[core]!=alternate[core]))
    assert reg["disagreement_core_fraction"]<.003,reg["disagreement_core_fraction"]
    def one_row(a,band,px,py,index,centers):
        start=index*len(UNITS)
        pick=(assigned>start)&(assigned<=start+len(UNITS))
        return np.where(pick,ink,0),np.where(pick,assigned-start,0)
    field=(raw,x,y,[704,760,801,837,875,937],int(x0),int(y0),reg)
    centers=[[np.median([p[0] for p in unit]) for unit in row] for row in ANCHORS]
    return split_sheet(field,centers,UNITS,LAB,DIGEST,"换序后五遍亲笔的墨迹分组",one_row,wide_tokens={"P(A)","P(B)"})


def main():
    cv2.setNumThreads(2);record=verify_prior();rows,reg=read_photo()
    original=load_trace(BLIND/"glyphs.npz")
    previous=[];one_page(PROMPT,SEED,LAB/"prior.png",revision=13,trace=previous,paper_name="operators")
    dump_trace(LAB/"prior.npz",previous)
    assert sha(LAB/"prior.png")==record["full"] and sha(LAB/"prior.npz")==record["trace"]
    control=[];one_page(ACTUAL_TEXT,SEED,LAB/"control.png",revision=13,trace=control,paper_name="operators")
    dump_trace(LAB/"control.npz",control)
    comparison=dict(original=record["full"],photo_sha256=DIGEST,observed=sha(LAB/"observed.npz"),
        original_text=PROMPT,transcribed_text=ACTUAL_TEXT,pre=score(original,rows),control=score(control,rows),
        thresholds={str(t):[readings(row,t) for row in rows] for t in (.34,.50)})
    save_score(LAB/"blind.json",comparison)
    print("Registration",reg["nearby"],reg["neighbor_writing"],reg["separator_strip"])
    for key in ("between","notation_width","relative_right_base","width","inside","axes"):
        print(key,comparison["pre"]["pred"][key],comparison["control"]["pred"][key],[r[key] for r in comparison["pre"]["real"]])


if __name__=="__main__":main()
