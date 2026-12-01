"""Add clean forms and local spacing from repetitions one and two only."""
from collections import defaultdict

import numpy as np

from handwriting_context import paper_window
from paper_render import mask_data
from round9_fit import contexts
from round12_study import BASES, LAB, PITCH, ROOT, TEXT, TIME, clear, layout, observed, read, save_json, sealed, sha


def fit():
    meta,prior=sealed()
    prior_layout=layout(prior,PITCH)
    roles=[f"r12/{i+1}-{c}" for i,c in enumerate(TEXT)]
    forms={}
    gaps=defaultdict(list)
    for n in (1,2):
        row=observed(n)
        m=layout(row,BASES[n-1])
        for i,(c,mask,box) in enumerate(row):
            if not clear(n,i):
                continue
            form=forms.setdefault(roles[i],dict(char=c,bank=[],bottom=[],sources=[]))
            form["bank"].append(mask_data(mask))
            form["sources"].append(dict(round=12,line=n,paper_line=10+n,index=i,box=box))
            form["bottom"].append(box[3]-BASES[n-1])
            if i and clear(n,i-1):
                gaps[i].append(m["gaps"][i-1])
    windows={k:{} for k in ("center","left","right")}
    contexts(TEXT,roles,windows)
    windows["wide"]={paper_window(TEXT,i,2):role for i,role in enumerate(roles)}
    windows={k:{name:role for name,role in pairs.items() if role in forms} for k,pairs in windows.items()}
    estimates={i:int(np.rint(np.median([prior_layout["gaps"][i-1],*values]))) for i,values in gaps.items()}
    day={k:v for k,v in forms[roles[TIME]].items() if k!="char"}
    assert [s["line"] for s in day["sources"]]==[2]
    patch=dict(train=[1,2],forms=forms,windows=windows,
               gaps={TEXT[i-1:i+1]:v for i,v in estimates.items()},
               context_gaps={paper_window(TEXT,i,1):v for i,v in estimates.items()},
               before={TEXT[i:i+2]:roles[i] for i in range(len(TEXT)-1) if roles[i] in forms},
               after={TEXT[i:i+2]:roles[i+1] for i in range(len(TEXT)-1) if roles[i+1] in forms},
               observed_gaps={str(i):v for i,v in gaps.items()},measured_han={"间":day},
               component_targets={},prior_prediction=meta["sha256"]["page"],
               base_profile=sha(ROOT/"round11"/"profile.json"),traces=[sha(LAB/f"observed-{n}.npz") for n in (1,2)])
    assert patch["traces"]==read(LAB/"blind.json")["traces"][:2]
    save_json(LAB/"profile.json",patch,keep=True)


if __name__=="__main__":
    fit()
