"""Score both sealed arithmetic lines in flat paper coordinates, retaining each position."""
from itertools import combinations
from statistics import mean
import json
import numpy as np

from expression_extract import LAB, LINES, readings
from operator_present import NEXT, predict
from operator_study import distance, outline, save_json
from round2_freeze import sha
from round3_score import ink_box, load_trace

SIGNS="+±=≠×÷"


def save_score(path,result):
    if not path.exists():
        save_json(path,result,keep=True)
        return
    # OpenCV's parallel contour transform may differ in the last floating-point digits.
    # Keep the first measurement byte-for-byte, and compare replays at much finer precision than reported.
    def equal(a,b):
        if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
        if isinstance(a,list):return isinstance(b,list) and len(a)==len(b) and all(equal(i,j) for i,j in zip(a,b))
        if isinstance(a,float):return abs(a-b)<1e-5
        return a==b
    assert equal(json.loads(path.read_text(encoding="utf8")),result),path


def layout(row):
    text="".join(c for c,_,_ in row)
    boxes=np.asarray([ink_box(x) for x in row])
    x,y=(boxes[:,:2]+boxes[:,2:]).T/2
    digits=[i for i,c in enumerate(text) if c.isascii() and c.isdigit()]
    axes={}
    for i,c in enumerate(text):
        if c not in SIGNS:continue
        a=max(j for j in digits if j<i)
        b=min(j for j in digits if j>i)
        # Positive means the symbol center lies above a line through the two neighbouring digit centers.
        axes[str(i)]=float(np.interp(x[i],x[[a,b]],y[[a,b]])-y[i])
    return dict(width=int(boxes[:,2].max()-boxes[:,0].min()),
                heights=(boxes[:,3]-boxes[:,1]).tolist(),widths=(boxes[:,2]-boxes[:,0]).tolist(),
                boxes=boxes.tolist(),gaps=(boxes[1:,0]-boxes[:-1,2]).tolist(),
                pitch=np.diff(x).tolist(),axes=axes)


def metrics(predicted, rows):
    pred=layout(predicted); targets=[layout(row) for row in rows]
    shape=[outline(a) for _,a,_ in predicted]
    observed=[[outline(a) for _,a,_ in row] for row in rows]
    diffs=[[distance(a,b) for a,b in zip(shape,line)] for line in observed]
    real_diffs=[[distance(a,b) for a,b in zip(first,second)] for first,second in combinations(observed,2)]
    err=lambda key:float(np.mean([np.abs(np.asarray(pred[key])-t[key]) for t in targets]))
    ax=float(np.mean([abs(y-t["axes"][i]) for i,y in pred["axes"].items() for t in targets]))
    summary=dict(outline=float(np.mean(diffs)),human_outline=float(np.mean(real_diffs)),gap=err("gaps"),
                 pitch=err("pitch"),axis=ax,width=err("width"))
    return dict(pred=pred,real=targets,errors=summary,outline_by_row=diffs)


def separate(trace):
    assert "".join(x[0] for x in trace)=="".join(LINES)
    return [trace[:len(LINES[0])],trace[len(LINES[0]):]]


def score(trace,groups):
    lines=[metrics(p,g) for p,g in zip(separate(trace),groups)]
    weights={"gap":[len(t)-1 for t in LINES],"axis":[sum(c in SIGNS for c in t) for t in LINES],
             "outline":list(map(len,LINES)),"width":[1,1]}
    totals={k:float(np.average([d["errors"][k] for d in lines],weights=w)) for k,w in weights.items()}
    return dict(lines=lines,total=totals)


def main():
    fixed=predict()
    result=score(load_trace(NEXT/"glyphs.npz"),readings())
    result.update(original_sha256=fixed["full"],photo_trace_sha256=sha(LAB/"observed.npz"),
                  units="Flat paper pixels. Gaps are signed ink-edge intervals. Axis is operator center height above the chord through adjacent digit centers. Contour distance is a percentage of the longer glyph side.")
    save_score(LAB/"blind.json",result)
    for label,r in zip(LINES,result["lines"]):
        p,rows=r["pred"],r["real"]
        print(label,p["width"],[v["width"] for v in rows],r["errors"])
        for i,c in enumerate(label):
            if c in SIGNS:
                print(c,i,"spacing",p["gaps"][i-1:i+1],[a["gaps"][i-1:i+1] for a in rows],
                      "axis",round(p["axes"][str(i)],1),[round(a["axes"][str(i)],1) for a in rows],
                      "size",(p["widths"][i],p["heights"][i]),[(a["widths"][i],a["heights"][i]) for a in rows])

if __name__=="__main__":main()
