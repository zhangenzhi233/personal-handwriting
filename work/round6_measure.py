"""Score the prediction sealed before seeing the five repetitions."""
from itertools import combinations
import json

import cv2
import numpy as np
from PIL import Image

from experiment import outline_pair
from expression_measure import save_score
from ink_samples import STUDY
from paper_render import projected_ink, render
from round2_freeze import sha
from round3_score import ink_box, load_trace
from round6_extract import DIGEST, FROZEN, LAB, verify_seal
from round6_prediction import TEXT, UNSAMPLED

COMMA=TEXT.index("，")
HAN=[i for i,c in enumerate(TEXT) if c!="，"]
GROUPS={"inferred":[i for i in HAN if TEXT[i] in UNSAMPLED],"sampled":[i for i in HAN if TEXT[i] not in UNSAMPLED]}
# These pen marks meet across a character or line boundary in the original photo.
# Keep every mark for line widths, but do not score an arbitrary cut as a true outline.
UNCLEAR={1:{2},2:{2},3:{0,1,2},4:{2}}


def real_rows():
    data=load_trace(LAB/"observed.npz");n=len(TEXT)
    rows=[data[j:j+n] for j in range(0,len(data),n)]
    assert len(rows)==5 and all("".join(z[0] for z in row)==TEXT for row in rows)
    return rows


def layout(row):
    boxes=np.asarray([ink_box(z) for z in row])
    centers=(boxes[:,0]+boxes[:,2])/2
    base=[float(np.median(boxes[sl,3])) for sl in (slice(None,COMMA),slice(COMMA+1,None))]
    return dict(boxes=boxes.tolist(),width=int(boxes[:,2].max()-boxes[:,0].min()),
        glyph_width=(boxes[:,2]-boxes[:,0]).tolist(),centers=np.diff(centers).tolist(),
        gaps=(boxes[1:,0]-boxes[:-1,2]).tolist(),bases=base,lift=base[0]-base[1],
        pause=[int(boxes[COMMA,0]-boxes[COMMA-1,2]),int(boxes[COMMA+1,0]-boxes[COMMA,2])],
        opening_span=int(boxes[:2,2].max()-boxes[:2,0].min()))


def summarize(values):
    return dict(n=len(values),mean=float(np.mean(values))) if values else dict(n=0,mean=None)


def score(pred,numbered):
    p=layout(pred);shape={i:[] for i in HAN};centers=[];gaps=[];width=[];lift=[]
    for n,row in numbered:
        r=layout(row);skip=UNCLEAR.get(n,set())
        for i in HAN:
            if i not in skip:shape[i].append(outline_pair(pred[i][1],row[i][1]))
        for i in range(len(TEXT)-1):
            if i in skip or i+1 in skip:continue
            centers.append(abs(p["centers"][i]-r["centers"][i]));gaps.append(abs(p["gaps"][i]-r["gaps"][i]))
        width.append(abs(p["width"]-r["width"]));lift.append(abs(p["lift"]-r["lift"]))
    return dict(layout=p,shape={k:summarize([x for i in members for x in shape[i]]) for k,members in GROUPS.items()},
        by_char={TEXT[i]:summarize(v) for i,v in shape.items()},centers=summarize(centers),gaps=summarize(gaps),
        width=summarize(width),lift=summarize(lift))


def natural(numbered):
    shapes={k:[] for k in GROUPS};centers=[];gaps=[]
    for (a,first),(b,second) in combinations(numbered,2):
        skip=UNCLEAR.get(a,set())|UNCLEAR.get(b,set());l,r=layout(first),layout(second)
        for group,indices in GROUPS.items():
            for i in indices:
                if i not in skip:shapes[group].append(outline_pair(first[i][1],second[i][1]))
        for i in range(len(TEXT)-1):
            if i not in skip and i+1 not in skip:
                centers.append(abs(l["centers"][i]-r["centers"][i]));gaps.append(abs(l["gaps"][i]-r["gaps"][i]))
    return dict(shape={k:summarize(v) for k,v in shapes.items()},centers=summarize(centers),gaps=summarize(gaps))


def on_paper(row,target,detail=None):
    geometry=json.loads((STUDY/"scene.json").read_text(encoding="utf8"))["geometry"]
    paper=Image.open(STUDY/"paper-input.jpg").convert("RGB")
    plane=np.zeros((geometry["uv_height"]+1,geometry["uv_width"]+1),np.float32)
    for _,a,(l,t,r,b) in row:np.maximum(plane[t:b,l:r],a,out=plane[t:b,l:r])
    cover=projected_ink(plane,geometry);result=render(paper,cover,geometry)
    if target.exists():
        assert np.array_equal(np.asarray(result),np.asarray(Image.open(target).convert("RGB"))),target
    else:result.save(target)
    changed=np.any(np.asarray(result)!=np.asarray(paper),axis=2)
    assert not np.any(changed&(cover==0)) and changed.sum()>700
    y,x=np.where(changed);bounds=(int(x.min()-14),int(y.min()-13),int(x.max()+15),int(y.max()+14))
    if detail:
        crop=result.crop(bounds)
        crop.resize((2*crop.width,2*crop.height),Image.Resampling.LANCZOS).save(detail)
    return dict(changed=int(changed.sum()),outside_ink=0,crop=list(bounds))


def main():
    cv2.setNumThreads(2);seal,original=verify_seal();rows=real_rows();numbered=list(enumerate(rows))
    check=json.loads((LAB/"source.json").read_text(encoding="utf8"))
    assert check["photo_sha256"]==DIGEST and check["uncovered_pixels"]==0
    replay=on_paper(original,FROZEN/"prediction.png")
    data=dict(seal=seal["image_sha256"],observed=sha(LAB/"observed.npz"),source=DIGEST,
        exclusions={str(k+1):[TEXT[i] for i in sorted(v)] for k,v in UNCLEAR.items()},
        original_replay=replay,real=[layout(row) for row in rows],prediction=score(original,numbered),human=natural(numbered))
    save_score(LAB/"blind.json",data)
    print("pred",[(k,data["prediction"][k]) for k in ("shape","centers","gaps","width","lift")],"human",data["human"])
    for key in ("width","pause","lift"):print(key,data["prediction"]["layout"][key],[x[key] for x in data["real"]])
    for i in GROUPS["inferred"]:
        print(TEXT[i],round(data["prediction"]["by_char"][TEXT[i]]["mean"],2),data["prediction"]["layout"]["glyph_width"][i],[x["glyph_width"][i] for x in data["real"]])


if __name__=="__main__":main()
