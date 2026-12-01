"""Read and compare the five new lines of numbered set notation with the sealed prediction."""
import json
from shutil import copyfile

import cv2
import numpy as np
from PIL import Image

from division_measure import assign_glyphs, paper_coordinates
from expression_measure import save_score
from ink_samples import FILES, OLD, ROOT, attenuation, clean
from round2_freeze import sha
from round3_register import features
from round3_score import load_trace
from set_measure import layout, observed_rows, score, split_sheet
from set_result import NEXT_DIR, NEXT_TEXT, SET_DIR, freeze_next

LAB=ROOT/"symbols"/"numbered-sets-study"
SOURCE = FILES / "numbered-sets-writing.jpg"
PHOTO=OLD/"numbered-sets-writing.jpg"
DIGEST="8dbc264ab3d3f2b48c00d0056e4fb423b7d0eb2643b2f4de7e7d2eefdb920155"
TEXT=NEXT_TEXT.replace(" ","")
RULERS=((61,203,1187,246),(53,1618,1204,1574))
FEATURES=[(57,58,538,202),(64,224,248,477),(305,222,507,473),(538,225,837,448),
          (44,1615,475,1671),(870,1574,1225,1639)]
CENTERS=[
    [361,395,419,444,459,483,505,520,543,566],
    [358,390,418,446,464,485,508,521,548,576],
    [359,391,420,445,464,486,511,523,549,583],
    [360,395,423,446,465,487,509,522,554,586],
    [361,398,425,450,467,489,511,524,556,592],
]
ROW_CENTERS=[(497,484),(535,520),(573,551),(608,585),(646,614)]


def verify_blind():
    fixed=freeze_next()
    for name,digest in fixed["inputs"].items():
        assert any(p.is_file() and sha(p)==digest for p in (ROOT/name,NEXT_DIR/"source"/name)),name
    return fixed


def earlier_set_check(photo,h):
    # These five old lines were excluded from registration and occupy the same height on the sheet.
    previous=Image.open(OLD/"set-expression-writing.jpg").convert("RGB")
    old_h=np.asarray(json.loads((SET_DIR/"source.json").read_text(encoding="utf8"))["registration"]["transform"])
    x,dx=features(previous,[(115,530,345,754)])
    y,dy=features(photo,[(59,480,300,724)])
    def match(a,b):
        return {p.queryIdx:p.trainIdx for p,q in cv2.BFMatcher().knnMatch(a,b,k=2) if p.distance<.62*q.distance}
    ab,ba=match(dx,dy),match(dy,dx)
    pairs=np.array([(x[i].pt,y[j].pt) for i,j in ab.items() if ba.get(j)==i],np.float32)
    _,idx=np.unique(np.round(pairs[:,0]),axis=0,return_index=True)
    a,b=pairs[idx,0],pairs[idx,1]
    projected=cv2.perspectiveTransform(a[None],h@np.linalg.inv(old_h))[0]
    error=np.linalg.norm(projected-b,axis=1)
    lengths=np.linalg.norm(projected[None,:]-projected[:,None],axis=2)
    observed=np.linalg.norm(b[None,:]-b[:,None],axis=2)
    sel=np.triu((lengths>70)&(lengths<180),1)
    return dict(n=len(a),median_px=float(np.median(error)),p90_px=float(np.percentile(error,90)),
                length_ratio=float(np.median(observed[sel]/lengths[sel])))


def sheet():
    LAB.mkdir(exist_ok=True)
    if not PHOTO.is_file():copyfile(SOURCE,PHOTO)
    assert sha(SOURCE)==sha(PHOTO)==DIGEST
    previous=Image.open(OLD/"expressions-writing.jpg").convert("RGB")
    photo=Image.open(PHOTO).convert("RGB")
    mapping,reg=paper_coordinates(previous,photo,current=FEATURES,near_box=(350,411,546,523),
                                  new_rules=RULERS,check_x=(348,603),adjust_to_rulers=False)
    cross=earlier_set_check(photo,np.array(reg["transform"]))
    assert cross["n"]>=25 and .96<cross["length_ratio"]<1.04,cross
    reg["previous_set"]=cross
    flat=Image.fromarray(cv2.remap(np.array(photo),mapping,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE))
    mx,my=mapping[:,:,0],mapping[:,:,1]
    top_limit=np.interp(mx,[337,382,430,516,612],[477,477,473,466,465])
    area=(mx>337)&(mx<609)&(my>top_limit)&(my<670)
    yy,xx=np.where(area);left,top=xx.min(),yy.min()
    win=np.s_[top:yy.max()+1,left:xx.max()+1]
    x,y=mx[win],my[win];ink=np.where(area[win],attenuation(flat)[win],0)
    frac=np.clip((x-360)/(582-360),0,1)
    centers=[(1-frac)*l+frac*r for l,r in ROW_CENTERS]
    bounds=[top_limit[win]]+[(a+b)/2 for a,b in zip(centers,centers[1:])]+[np.full_like(x,670)]
    return ink,x,y,bounds,int(left),int(top),reg


def soft_components(core):
    count,labels,_,_=cv2.connectedComponentsWithStats(np.uint8(core),8)
    _,nearest=cv2.distanceTransformWithLabels(np.uint8(~core),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    lookup=np.zeros(nearest.max()+1,np.int32)
    lookup[nearest[core]]=labels[core]
    return count,labels,lookup[nearest]


def extract():
    field=sheet();ink,x,y=field[:3]
    frac=np.clip((x-360)/(582-360),0,1)
    tracks=[(1-frac)*l+frac*r for l,r in ROW_CENTERS]
    n,components,expanded=soft_components(clean(ink)>.16)
    row_ids=np.zeros(n,np.int16)
    for k in range(1,n):
        pts=components==k
        row_ids[k]=1+np.argmin([np.median(np.abs(y[pts]-track[pts])) for track in tracks])
    row_map=row_ids[expanded]
    def split_line(a,_,px,py,j,centers):
        line,owner=assign_glyphs(a,row_map==j+1,px,centers,thresholds=(.32,.38,.45,.50,.56,.60,.64,.68))
        # The low tail of the final B in line two extends under the equals sign.
        # Retain whole connected strokes for these last two glyphs, where they are cleanly separated.
        n,labels,soft=soft_components(line>.16)
        for k in range(1,n):
            middle=np.median(px[labels==k])
            i=int(np.argmin(np.abs(centers-middle)))
            if i>=8:owner[soft==k]=i+1
        return line,owner
    return split_sheet(field,CENTERS,TEXT,LAB,DIGEST,"带圈序号集合式的 50 个字样",split_line)


def detail(row,threshold=.42):
    info=layout(row,threshold);b=np.asarray(info["boxes"])
    marker,first=b[:2]
    return dict(circle_height=info["heights"][0],circle_width=int(marker[2]-marker[0]),
                circle_gap=info["gaps"][0],circle_center_lift=float((first[1]+first[3]-marker[1]-marker[3])/2),
                b_heights=[info["heights"][i] for i in (1,6,9)],b_widths=[int(b[i,2]-b[i,0]) for i in (1,6,9)],
                sign_difference=info["signs"]["∪"]["height"]-info["signs"]["∩"]["height"],
                body_width=int(b[1:,2].max()-b[1:,0].min()))


def scored(pred,rows):
    stats=score(pred,rows);p=detail(pred);d=[detail(r) for r in rows]
    stats["marker_and_letters"]={"prediction":p,"observed":d}
    for key in ("circle_gap","circle_height","circle_center_lift","b_heights","body_width"):
        stats["errors"][key]=float(np.mean([np.abs(np.asarray(p[key])-item[key]) for item in d]))
    return stats


def main():
    cv2.setNumThreads(2);fixed=verify_blind()
    rows,reg=extract()
    result=scored(load_trace(NEXT_DIR/"glyphs.npz"),rows)
    result.update(frozen_sha256=fixed["full"],photo_sha256=DIGEST,trace=sha(LAB/"observed.npz"),
                  edge_check={str(t):[detail(row,t) for row in rows] for t in (.34,.50)})
    save_score(LAB/"blind.json",result)
    print("paper",reg["nearby"],reg["previous_set"],"widths",result["pred"]["width"],[q["width"] for q in result["real"]])
    for name in ("∩","∪"):
        p=result["pred"]["signs"][name];series=[q["signs"][name] for q in result["real"]]
        print(name,"height/left/right",[(k,p[k],[v[k] for v in series]) for k in ("height","left","right")])
    print(result["marker_and_letters"])


if __name__=="__main__":main()
