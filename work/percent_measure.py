"""Read intact numeral pairs and percent signs in the photographed five-line comparison."""
from itertools import combinations
import json
from shutil import copyfile

import cv2
import numpy as np
from PIL import Image

from division_measure import paper_coordinates
from expression_measure import save_score
from ink_samples import FILES, OLD, ROOT, attenuation, clean
from numbered_measure import LAB as NUMBERED, soft_components
from numbered_result import PERCENT_DIR, PERCENT_TEXT, freeze_percent
from operator_study import distance, outline
from round2_freeze import sha
from round3_score import joint, load_trace
from set_measure import layout, observed_rows, split_sheet

LAB=ROOT/"symbols"/"percent-comparison-study"
SOURCE = FILES / "percent-comparison-writing.jpg"
PHOTO=OLD/"percent-comparison-writing.jpg"
DIGEST="85e8400e3cdfc364c1c5da4405676ca8df109b656eac7d74edb5ca09d51ddc49"
UNITS=("②","25","%","≤","50","%")
FEATURES=[(104,113,549,239),(106,272,278,502),(338,270,519,499),(555,268,831,468),
          (96,1575,496,1622),(865,1555,1208,1606)]
RULERS=((104,248,1175,266),(103,1571,1199,1549))
# A percent sign has an upper mark, a slash and a lower mark. The nearest pair of marks
# across rows is only a few pixels apart. Coordinates identify them in the original photo.
ANCHORS=[
    [[(678,490)],[(727,491)],[(748,478),(748,493),(749,500)],[(778,487),(775,494)],[(804,488),(819,489)],[(837,477),(837,490),(838,500)]],
    [[(680,529)],[(725,525)],[(745,515),(744,527),(746,534)],[(779,523),(774,534)],[(810,525)],[(838,510),(837,524),(838,533)]],
    [[(682,564)],[(726,559)],[(746,546),(746,562),(749,566)],[(779,553),(776,564)],[(814,555)],[(842,542),(841,555),(840,566)]],
    [[(686,595)],[(729,592)],[(753,579),(753,591),(754,597)],[(782,584),(778,595)],[(812,587)],[(844,574),(843,587),(843,595)]],
    [[(687,628)],[(723,629),(735,629)],[(755,618),(754,635),(755,638)],[(787,622),(784,635)],[(821,624)],[(848,606),(847,623),(846,633)]],
]


def verify_blind():
    fixed=freeze_percent()
    for name,digest in fixed["inputs"].items():
        assert any(p.is_file() and sha(p)==digest for p in (ROOT/name,PERCENT_DIR/"source"/name)),name
    return fixed


def nearby_strokes(photo,transform,*,previous_photo=OLD/"numbered-sets-writing.jpg",previous_lab=NUMBERED,points=None):
    """Check old strokes bracketing the new writing, outside the feature-fitting boxes."""
    previous=np.asarray(Image.open(previous_photo).convert("L"))
    old_h=np.asarray(json.loads((previous_lab/"source.json").read_text(encoding="utf8"))["registration"]["transform"])
    h=transform@np.linalg.inv(old_h)
    projected=cv2.warpPerspective(previous,h,photo.size,flags=cv2.INTER_CUBIC)
    current=np.asarray(photo.convert("L"))
    if points is None:
        points=[(x,y) for x in (360,444,510,568) for y in (491,532,569,606,641)]
        points.extend((x,y) for x in (927,974,1036,1094) for y in (302,350,417))
    predicted=cv2.perspectiveTransform(np.array([points],np.float32),h)[0]
    anchors=[];offsets=[];quality=[]
    for x,y in np.rint(predicted).astype(int):
        patch=projected[y-14:y+15,x-13:x+14]
        if patch.std()<11:continue
        hay=current[y-24:y+25,x-23:x+24]
        response=cv2.matchTemplate(hay,patch,cv2.TM_CCOEFF_NORMED)
        _,corr,_,(dx,dy)=cv2.minMaxLoc(response)
        if corr<.65 or not (0<dx<20 and 0<dy<20):continue
        anchors.append((x,y));offsets.append((dx-10,dy-10));quality.append(corr)
    assert len(anchors)>=14
    anchors=np.asarray(anchors);offsets=np.asarray(offsets)
    def spans(a):return np.linalg.norm(a[:,None]-a[None],axis=2)
    span=spans(anchors);check=np.triu((span>=60)&(span<=200),1)
    ratio=spans(anchors+offsets)[check]/span[check]
    return dict(points=len(anchors),median_correlation=float(np.median(quality)),
                p90_position_px=float(np.percentile(np.linalg.norm(offsets,axis=1),90)),
                median_scale_ratio=float(np.median(ratio)),scale_p10_p90=np.percentile(ratio,[10,90]).tolist())


def sheet():
    LAB.mkdir(exist_ok=True)
    if not PHOTO.exists():copyfile(SOURCE,PHOTO)
    assert sha(SOURCE)==sha(PHOTO)==DIGEST
    photo=Image.open(PHOTO).convert("RGB");reference=Image.open(OLD/"expressions-writing.jpg").convert("RGB")
    mapping,reg=paper_coordinates(reference,photo,current=FEATURES,near_box=(633,407,850,518),
                                  new_rules=RULERS,check_x=(665,859),adjust_to_rulers=False)
    reg["neighbor_writing"]=nearby_strokes(photo,np.array(reg["transform"]))
    assert .97<reg["neighbor_writing"]["median_scale_ratio"]<1.03,reg["neighbor_writing"]
    flat=Image.fromarray(cv2.remap(np.asarray(photo),mapping,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE))
    mx,my=mapping.transpose(2,0,1)
    select=(mx>651)&(mx<869)&(my>462)&(my<650)
    yy,xx=np.where(select);x0,y0=xx.min(),yy.min()
    win=np.s_[y0:yy.max()+1,x0:xx.max()+1]
    x,y=mx[win],my[win];field=np.where(select[win],attenuation(flat)[win],0)
    # Scalar bounds are only a display order; every stroke is assigned by its complete component.
    return (field,x,y,[462,509,544,576,606,650],int(x0),int(y0),reg)


def owners(ink,x,y,threshold,anchors=ANCHORS):
    count,components,nearest=soft_components(ink>threshold)
    centers=np.array([p for row in anchors for group in row for p in group])
    groups=np.array([1+r*len(row)+i for r,row in enumerate(anchors) for i,g in enumerate(row) for _ in g])
    labels=np.zeros(count,np.int16)
    for k in range(1,count):
        mask=components==k
        midpoint=[np.median(x[mask]),np.median(y[mask])]
        labels[k]=groups[np.argmin(np.square(centers-midpoint).sum(axis=1))]
    return labels[nearest]


def split_groups(field,units,points,lab,digest,title):
    ink=clean(field[0]);x,y=field[1:3]
    owner=owners(ink,x,y,.32,points)
    alt=owners(ink,x,y,.40,points)
    core=ink>.45
    assert np.mean(owner[core]!=alt[core])<.001
    anchors=[[np.median([p[0] for p in g]) for g in row] for row in points]
    def split_group(a,band,px,py,j,centers):
        start=j*len(units)
        pick=(owner>start)&(owner<=start+len(units))
        return np.where(pick,ink,0),np.where(pick,owner-start,0)
    return split_sheet(field,anchors,units,lab,digest,title,split_group)


def extract():
    return split_groups(sheet(),UNITS,ANCHORS,LAB,DIGEST,"百分数不等式逐组核对")


def measured_rows():
    return observed_rows(LAB,UNITS)


def group_prediction(row):
    if tuple(c for c,_,_ in row)==UNITS:return row
    assert "".join(c for c,_,_ in row)==PERCENT_TEXT.replace(" ","")
    grouped=[]
    for name,start,end in zip(UNITS,(0,1,3,4,5,7),(1,3,4,5,7,8)):
        parts=row[start:end]
        if len(parts)==1:grouped.append(parts[0]);continue
        mask,_=joint(parts)
        l=min(p[2][0] for p in parts);t=min(p[2][1] for p in parts)
        grouped.append((name,mask,[l,t,l+mask.shape[1],t+mask.shape[0]]))
    return grouped


def readings(row,threshold=.42):
    info=layout(row,threshold);boxes=np.asarray(info["boxes"])
    x,y=((boxes[:,:2]+boxes[:,2:])/2).T
    axis=float(np.interp(x[3],x[[1,4]],y[[1,4]])-y[3])
    info.update(axis=axis,widths=(boxes[:,2]-boxes[:,0]).tolist(),
                digit_to_percent=[info["gaps"][1],info["gaps"][4]],
                percent_heights=[info["heights"][2],info["heights"][5]],
                less_height=info["heights"][3],marker_gap=info["gaps"][0])
    return info


def score(pred,rows):
    p=readings(pred);r=[readings(row) for row in rows]
    errors={k:float(np.mean([np.abs(np.array(p[k])-sample[k]) for sample in r]))
            for k in ("gaps","width","widths","heights","axis","marker_gap","digit_to_percent","percent_heights","less_height")}
    shapes=[outline(a) for _,a,_ in pred]
    observed=[[outline(a) for _,a,_ in row] for row in rows]
    def differences(a,b):return [distance(i,j) for i,j in zip(a,b)]
    errs=np.array([differences(shapes,s) for s in observed])
    errors["contour"]=float(errs.mean());errors["percent_contour"]=float(errs[:,[2,5]].mean())
    errors["human_contour"]=float(np.mean([differences(a,b) for a,b in combinations(observed,2)]))
    return dict(pred=p,real=r,errors=errors,contour_by_row=errs.tolist())


def main():
    cv2.setNumThreads(2);saved=verify_blind()
    rows,reg=extract()
    original=group_prediction(load_trace(PERCENT_DIR/"glyphs.npz"));result=score(original,rows)
    result.update(full_sha256=saved["full"],photo_sha256=DIGEST,trace_sha256=sha(LAB/"observed.npz"),
                  thresholds={str(t):[readings(r,t) for r in rows] for t in (.34,.50)})
    save_score(LAB/"blind.json",result)
    print("local geometry",reg["nearby"],reg["neighbor_writing"])
    for k in ("width","widths","gaps","percent_heights","less_height","axis"):
        print(k,result["pred"][k],[r[k] for r in result["real"]])


if __name__=="__main__":main()
