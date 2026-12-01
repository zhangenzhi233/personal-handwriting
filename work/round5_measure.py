"""Compare the sealed traces with the new five, with a visible overlap marked before scoring."""
from itertools import combinations
import json
import numpy as np
from round2_freeze import sha
from round3_score import ink_box,load_trace,bridge
from experiment import outline_pair
from round5_extract import extract
from round5_prediction import TEXT
from round5_register import LAB,FROZEN,seal_check

C=TEXT.index("，")
HAN=[i for i,ch in enumerate(TEXT) if ch!="，"]
PAIRS=list(range(len(TEXT)-1))
# In the fifth line 车 and the left-hand strokes of 驶 are heavily superposed.
UNCLEAR={4:{1,2}}


def layout(row):
    assert "".join(c for c,_,_ in row)==TEXT
    boxes=[ink_box(entry) for entry in row]
    centers=np.array([(l+r)/2 for l,t,r,b in boxes])
    height=float(np.median([boxes[i][3]-boxes[i][1] for i in HAN]))
    dy=float(np.median([b[3] for b in boxes[:C]])-np.median([b[3] for b in boxes[C+1:]]))
    return {"boxes":boxes,"height":height,"width":max(b[2] for b in boxes)-min(b[0] for b in boxes),
            "edge":[b[0]-a[2] for a,b in zip(boxes,boxes[1:])],
            "center":np.diff(centers).tolist(),"center_h":(np.diff(centers)/height).tolist(),
            "lift":dy,"slow_shape":outline_pair(row[C+1][1],row[C+2][1]),
            "drive_bridge":bridge(row[2:4]),"drive_span":max(b[2] for b in boxes[2:4])-min(b[0] for b in boxes[2:4]),
            "clause_gap":boxes[C+1][0]-boxes[C-1][2]}


def clear_at(i,row):
    return i not in UNCLEAR.get(row,())


def compare(pred,numbered):
    p=layout(pred)
    shape={i:[] for i in HAN};center={i:[] for i in PAIRS};edge={i:[] for i in PAIRS};norm=[]
    per_row=[];w=[];lift=[]
    for nr,row in numbered:
        r=layout(row);per=[]
        for i in HAN:
            if clear_at(i,nr):shape[i].append(outline_pair(pred[i][1],row[i][1]))
        for i in PAIRS:
            if clear_at(i,nr) and clear_at(i+1,nr):
                gap=abs(p["center"][i]-r["center"][i]);per.append(gap);center[i].append(gap)
                edge[i].append(abs(p["edge"][i]-r["edge"][i]))
                norm.append(abs(p["center_h"][i]-r["center_h"][i]))
        w.append(abs(p["width"]-r["width"]));lift.append(abs(p["lift"]-r["lift"]));per_row.append(float(np.mean(per)))
    def summary(x):
        flat=sum(x.values(),[])
        return {"mean":float(np.mean(flat)),"n":len(flat),"by_position":{i:float(np.mean(v)) for i,v in x.items()}}
    return {"layout":p,"shape":summary(shape),"center":summary(center),"edge":summary(edge),"normalized_center":float(np.mean(norm)),
            "per_row_centers":per_row,"width_mae":float(np.mean(w)),"lift_mae":float(np.mean(lift))}


def controls():
    spec=seal_check();out={}
    for key,info in spec["controls"].items():
        row=load_trace(FROZEN/info["trace"]);p=layout(row)
        assert p["boxes"]==info["boxes"] and p["edge"]==info["edge"] and p["width"]==info["width"]
        out[key]=row
    return out


def run():
    real=extract();ref=controls();obs=[layout(row) for row in real]
    raw={k:compare(r,list(enumerate(real))) for k,r in ref.items()}
    natural=[];pitches=[]
    for a,b in combinations(range(5),2):
        for i in HAN:
            if clear_at(i,a) and clear_at(i,b):natural.append(outline_pair(real[a][i][1],real[b][i][1]))
        for i in PAIRS:
            if all(clear_at(j,n) for j in (i,i+1) for n in (a,b)):
                pitches.append(abs(obs[a]["center"][i]-obs[b]["center"][i]))
    record={"manifest_sha256":sha(FROZEN/"predictions.json"),"extract_sha256":sha(LAB.parent/"round5_extract.py"),
            "excluded":{"5":["车","驶"]},"reason":"The two handwritten glyphs overlap on the fifth row; exclude their individual contours and the three affected neighboring distances. Preserve the intact line for whole-line measures.",
            "natural_shape":float(np.mean(natural)),"natural_center":float(np.mean(pitches)),"real":obs,"controls":raw}
    (LAB/"blind-results.json").write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf8")
    for k in ("width","lift","slow_shape","drive_span","drive_bridge"):
        print(k,[round(x[k],2) if isinstance(x[k],float) else x[k] for x in obs])
    for k,g in raw.items():print(k,g["shape"]["n"],g["center"]["n"],*[round(g[n]["mean"],3) for n in ("shape","center","edge")],g["layout"]["width"],g["layout"]["lift"],round(g["layout"]["slow_shape"],2),g["layout"]["drive_bridge"])
    print("natural",record["natural_shape"],record["natural_center"])
    for i in PAIRS:print(TEXT[i:i+2],raw["prior"]["layout"]["edge"][i],raw["current"]["layout"]["edge"][i],[g["edge"][i] for g in obs])


if __name__=="__main__":run()
