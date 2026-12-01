"""Fit the observed 问 and its neighbors on the two designated samples."""
from collections import defaultdict

import numpy as np

from handwriting_context import paper_window
from paper_render import mask_data
from round7_fit import style_view
from round9_fit import contexts
from round11_study import LAB, PITCH, QUESTION, ROOT, TEXT, base_for, clear, layout, observed, save_json, sealed, sha


def fit():
    meta,prior = sealed()
    prior_layout = layout(prior,PITCH)
    roles = [f"r11/{i+1}-{ch}" for i,ch in enumerate(TEXT)]
    forms = {}
    measured_gaps = defaultdict(list)
    refs = []
    for n in (1,2):
        row = observed(n)
        m = layout(row,base_for(n))
        for i,(ch,mask,box) in enumerate(row):
            if not clear(n,i):
                continue
            form = forms.setdefault(roles[i],dict(char=ch,bank=[],bottom=[],sources=[]))
            src = dict(round=11,line=n,paper_line=5+n,index=i,box=box)
            form["bank"].append(mask_data(mask))
            form["sources"].append(src)
            form["bottom"].append(box[3]-base_for(n))
            if i == QUESTION:
                refs.append(style_view(mask))
            if i and clear(n,i-1):
                measured_gaps[i].append(m["gaps"][i-1])
    assert len(forms)==len(TEXT) and len(refs)==2
    windows = {key:{} for key in ("center","left","right")}
    contexts(TEXT,roles,windows)
    windows["wide"] = {paper_window(TEXT,i,2):key for i,key in enumerate(roles)}
    estimates = {i:int(np.rint(np.median([prior_layout["gaps"][i-1],*v]))) for i,v in measured_gaps.items()}
    refs_file = LAB/"component-refs.npz"
    np.savez_compressed(refs_file,问=np.stack(refs))
    measured = {k:v for k,v in forms[roles[QUESTION]].items() if k!="char"}
    patch = dict(train=[1,2],forms=forms,windows=windows,
                 gaps={TEXT[i-1:i+1]:v for i,v in estimates.items()},
                 context_gaps={paper_window(TEXT,i,1):v for i,v in estimates.items()},
                 before={TEXT[i:i+2]:roles[i] for i in range(len(TEXT)-1)},
                 after={TEXT[i:i+2]:roles[i+1] for i in range(len(TEXT)-1)},
                 observed_gaps={str(i):vals for i,vals in measured_gaps.items()},measured_han={"问":measured},
                 component_targets={"间":"问"},component_ref_files={"问":"round11/component-refs.npz"},
                 component_sources=measured["sources"],refs_sha256=sha(refs_file),
                 prior_prediction=meta["sha256"]["page"],base_profile=sha(ROOT/"round10"/"profile.json"),
                 traces=[sha(LAB/f"observed-{n}.npz") for n in (1,2)])
    save_json(LAB/"profile.json",patch,keep=True)


if __name__ == "__main__":
    fit()
