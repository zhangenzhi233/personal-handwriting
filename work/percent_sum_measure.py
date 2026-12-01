"""Blind comparison of the three percentages on each of five handwritten equality lines."""
from itertools import combinations
import json
from shutil import copyfile

import cv2
import numpy as np
from PIL import Image

from division_measure import paper_coordinates
from expression_measure import save_score
from ink_samples import FILES, OLD, ROOT, attenuation
from operator_study import distance, outline
from percent_measure import LAB as COMPARISON, PHOTO as LAST_PHOTO, nearby_strokes, split_groups
from percent_result import NEXT_DIR as BLIND, freeze_next
from round2_freeze import sha
from round3_score import load_trace
from set_measure import layout, observed_rows

LAB=ROOT/"symbols"/"percent-sum-study"
SOURCE = FILES / "percent-sum-writing.jpg"
PHOTO=OLD/"percent-sum-writing.jpg"
DIGEST="cb386b6f30a79e55e0ab174779be5d457045a0b24ebb3cb415673c40cc749141"
UNITS=("②","50","%","=","25","%","+","25","%")
FEATURES=[(76,107,544,241),(79,277,255,519),(309,271,515,510),(545,271,836,477),
          (75,1604,495,1656),(850,1567,1217,1617)]
RULERS=((74,254,1189,268),(94,1607,1192,1559))
ANCHORS=[
    [[(911,497)],[(955,495)],[(979,483),(978,499),(978,508)],[(1006,495),(1006,503)],[(1039,499)],
     [(1066,486),(1063,500),(1063,512)],[(1091,495)],[(1114,498),(1128,498)],[(1152,484),(1150,496),(1149,508)]],
    [[(908,542)],[(951,538)],[(979,525),(974,543),(977,551)],[(1007,539),(1008,546)],[(1034,542),(1049,540)],
     [(1071,529),(1066,546),(1066,557)],[(1095,539)],[(1128,543)],[(1153,528),(1148,550)]],
    [[(906,584)],[(942,581),(956,585)],[(972,571),(971,590)],[(1006,580),(1010,587)],[(1045,584)],
     [(1070,571),(1068,585),(1068,596)],[(1098,582)],[(1134,586)],[(1159,571),(1156,593)]],
    [[(908,626)],[(940,627),(954,620)],[(969,607),(967,633)],[(1003,619),(1005,627)],[(1040,625)],
     [(1063,615),(1057,636)],[(1090,622)],[(1121,624)],[(1142,626)]],
    [[(909,662)],[(943,665)],[(973,652),(970,674)],[(1001,659),(1003,667)],[(1042,666)],
     [(1065,652),(1061,673)],[(1089,663)],[(1120,668)],[(1147,652),(1142,668),(1144,679)]],
]


def verify_blind():
    fixed=freeze_next()
    for name,digest in fixed["inputs"].items():
        assert any(p.is_file() and sha(p)==digest for p in (ROOT/name,BLIND/"source"/name)),name
    return fixed


def extract():
    LAB.mkdir(exist_ok=True)
    if not PHOTO.is_file():copyfile(SOURCE,PHOTO)
    assert sha(PHOTO)==sha(SOURCE)==DIGEST
    photo=Image.open(PHOTO).convert("RGB")
    reference=Image.open(OLD/"expressions-writing.jpg").convert("RGB")
    m,reg=paper_coordinates(reference,photo,current=FEATURES,near_box=(630,393,850,518),
                            new_rules=RULERS,check_x=(888,1175),adjust_to_rulers=False)
    points=[(x,y) for x in (917,966,1016,1072) for y in (298,346,382,413,445)]
    points.extend((x,y) for x in (679,733,779,822,845) for y in (490,525,556,587,625))
    reg["neighbor_writing"]=nearby_strokes(photo,np.array(reg["transform"]),previous_photo=LAST_PHOTO,
                                          previous_lab=COMPARISON,points=points)
    assert .97<reg["neighbor_writing"]["median_scale_ratio"]<1.03
    flat=Image.fromarray(cv2.remap(np.asarray(photo),m,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE))
    mx,my=m.transpose(2,0,1)
    select=(mx>879)&(mx<1178)&(my>473)&(my<690)
    yy,xx=np.where(select);x0,y0=xx.min(),yy.min()
    win=np.s_[y0:yy.max()+1,x0:xx.max()+1]
    ink=np.where(select[win],attenuation(flat)[win],0)
    field=(ink,mx[win],my[win],[473,518,565,603,646,690],int(x0),int(y0),reg)
    return split_groups(field,UNITS,ANCHORS,LAB,DIGEST,"百分数等式与三个百分号逐组核对")


def bridged(a,relative):
    """One connected trace spanning both margins of a numeral pair in this rasterization."""
    mask=np.uint8(a>max(.085,relative*np.percentile(a[a>.08],85)))
    _,labels=cv2.connectedComponents(mask,8)
    xs=np.where(mask)[1];l,r=int(xs.min()),int(xs.max())
    margin=max(2,round(.15*(r-l+1)))
    left=set(np.unique(labels[:,l:l+margin]));right=set(np.unique(labels[:,r-margin+1:r+1]))
    return bool((left&right)-{0})


def readings(row,threshold=.42):
    info=layout(row,threshold);b=np.asarray(info["boxes"])
    x,y=((b[:,:2]+b[:,2:])/2).T
    axes=[float(np.interp(x[i],x[[l,r]],y[[l,r]])-y[i]) for i,l,r in [(3,1,4),(6,4,7)]]
    perc=[float(y[i]-y[i-1]) for i in (2,5,8)]
    info.update(widths=(b[:,2]-b[:,0]).tolist(),marker_gap=info["gaps"][0],axes=axes,
                percent_gaps=[info["gaps"][i] for i in (1,4,7)],
                operator_gaps=[info["gaps"][i] for i in (2,3,5,6)],
                percent_heights=[info["heights"][i] for i in (2,5,8)],percent_drop=perc,
                pairs_width=[int(b[i,2]-b[i,0]) for i in (1,4,7)],
                connected=[bridged(row[i][1],threshold) for i in (1,4,7)])
    return info


def score(pred,rows):
    p=readings(pred);actual=[readings(row) for row in rows]
    errors={k:float(np.mean([np.abs(np.array(p[k])-s[k]) for s in actual])) for k in
            ("width","gaps","marker_gap","percent_gaps","operator_gaps","heights","axes","percent_drop","percent_heights","pairs_width")}
    # The circle in row three has a thick inner stroke. Score body contours consistently
    # across all rows and retain the complete item marker for position and width measurements.
    def contours(group):return [outline(a) for _,a,_ in group[1:]]
    body=contours(pred);bodies=[contours(r) for r in rows]
    def deltas(a,b):return [distance(i,j) for i,j in zip(a,b)]
    comparison=np.array([deltas(body,r) for r in bodies])
    errors.update(body_contour=float(comparison.mean()),
                  human_body_contour=float(np.mean([deltas(a,b) for a,b in combinations(bodies,2)])))
    return dict(pred=p,real=actual,errors=errors)


def main():
    cv2.setNumThreads(2);fixed=verify_blind();rows,registration=extract()
    pred=load_trace(BLIND/"glyphs.npz");assert tuple(c for c,_,_ in pred)==UNITS
    result=score(pred,rows);result.update(original=fixed["full"],photo_sha256=DIGEST,trace_sha256=sha(LAB/"observed.npz"),
        thresholds={str(t):[readings(r,t) for r in rows] for t in (.34,.50)})
    save_score(LAB/"blind.json",result)
    print("registration",registration["nearby"],registration["neighbor_writing"])
    for k in ("width","marker_gap","percent_gaps","operator_gaps","pairs_width","connected","percent_heights","percent_drop","axes"):
        print(k,result["pred"][k],[r[k] for r in result["real"]])


if __name__=="__main__":main()
