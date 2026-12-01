"""Learn ink widths and neighbor placement on the first two right-hand lines."""
from collections import defaultdict
from statistics import median
from math import floor

from handwriting_context import paper_window
from paper_render import mask_data
from round13_study import BASES, CONTACT, LAB, ROOT, TEXT, clear, layout, observed, read, save_json, sealed, sha


def fit():
    meta,_=sealed()
    forms={}
    wide={}
    net=defaultdict(list)
    steps=defaultdict(list)
    for n in (1,2):
        row=observed(n)
        m=layout(row,BASES[n-1])
        for i,(c,mask,box) in enumerate(row):
            if clear(n,i):
                role=f"r13/{i+1}-{c}"
                form=forms.setdefault(role,dict(char=c,bank=[],bottom=[],sources=[]))
                form["bank"].append(mask_data(mask))
                form["bottom"].append(box[3]-BASES[n-1])
                form["sources"].append(dict(round=13,line=n,paper_line=10+n,index=i,box=box))
                wide[paper_window(TEXT,i,2)]=role
            if i and (i-1,i) not in CONTACT[n]:
                key=paper_window(TEXT,i,1)
                net[key].append(m["gaps"][i-1])
                if clear(n,i-1) and clear(n,i):
                    steps[key].append(m["centers"][i-1])
    advances={}
    for key,gaps in net.items():
        rule=dict(gap=floor(median(gaps)+.5))
        if len(steps[key])==2:
            # Keep the center distance independent of which authentic variants
            # are drawn. Cap overlap at the most interleaved measured example.
            rule.update(step=median(steps[key]),minimum=min(0,min(gaps)))
        advances[key]=rule
    patch=dict(train=[1,2],forms=forms,windows={"wide":wide},advances=advances,
               before={},after={},gaps={},context_gaps={},measured_han={},component_targets={},
               observations={k:dict(gaps=v,steps=steps[k]) for k,v in net.items()},
               prior_prediction=meta["sha256"]["page"],base_profile=sha(ROOT/"round12"/"profile.json"),
               traces=[sha(LAB/f"observed-{n}.npz") for n in (1,2)])
    assert patch["traces"]==read(LAB/"blind.json")["traces"][:2]
    save_json(LAB/"profile.json",patch,keep=True)


if __name__=="__main__":
    fit()
