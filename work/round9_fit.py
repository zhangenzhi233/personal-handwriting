"""Calibrate on the first two new lines, retaining the earlier ruled-paper contexts."""
from collections import defaultdict

import numpy as np

from handwriting_context import context
from paper_render import mask_data
from round7_fit import style_view
from round8_study import OBSERVED as OLD_TEXT
from round9_study import LAB, PRIOR, TEXT, base_for, clear, layout, observed, read, save_json, sealed, sha


def contexts(text,roles,windows):
    for i,role in enumerate(roles):
        windows["center"][context(text,i)]=role
        if i+2<len(text):windows["right"][text[i:i+3]]=role
        if i>=2:windows["left"][text[i-2:i+1]]=role


def fit():
    meta,prior=sealed()
    old=read(PRIOR/"profile.json")
    roles=[f"r9/{i+1}-{c}" for i,c in enumerate(TEXT)]
    forms={};actual=defaultdict(list);refs=defaultdict(list)
    for n in (1,2):
        row=observed(n);base=base_for(n);measure=layout(row,base)
        for i,(c,a,box) in enumerate(row):
            if not clear(i,n):continue
            role=roles[i]
            form=forms.setdefault(role,dict(char=c,bank=[],bottom=[],sources=[]))
            form["bank"].append(mask_data(a));form["bottom"].append(box[3]-base)
            form["sources"].append(dict(round=9,line=n,paper_line=5+n,index=i,box=box))
            if c not in "，。":refs[role].append(a)
            if i+1<len(row) and clear(i+1,n):
                actual[TEXT[i:i+2]].append(measure["gaps"][i])
    assert len(forms)==len(TEXT)
    windows={k:{} for k in ("center","left","right")}
    old_roles=[f"{c}{i+1}" for i,c in enumerate(OLD_TEXT)]
    assert all(role in old["forms"] for role in old_roles)
    contexts(OLD_TEXT,old_roles,windows)
    contexts(TEXT,roles,windows)
    prior_gaps=dict(zip((TEXT[i:i+2] for i in range(len(TEXT)-1)),layout(prior,64)["gaps"]))
    gaps={pair:int(np.rint(np.median([prior_gaps[pair],*vals]))) for pair,vals in actual.items()}
    # Use a generic pause only when the exact pair has no measured spacing.
    pool=defaultdict(list)
    for item in (old["observed_gaps"],actual):
        for pair,vals in item.items():
            if pair[1] in "，。":pool["before"+pair[1]].extend(vals)
            if pair[0]=="，":pool["after，"].extend(vals)
    # Each character contributes at most one pair of clean same-position
    # forms to the reference pool for predicting a previously unseen glyph.
    selected={}
    for role,masks in refs.items():
        c=forms[role]["char"]
        if len(masks)==2 and c not in selected:selected[c]=role
    ref_file=LAB/"style-refs.npz"
    np.savez_compressed(ref_file,chars=np.array(list(selected)),
                        refs=np.stack([[style_view(a) for a in refs[role]] for role in selected.values()]))
    patch=dict(train=[1,2],forms=forms,windows=windows,gaps=gaps,
               before={TEXT[i:i+2]:roles[i] for i in range(len(TEXT)-1)},
               after={TEXT[i:i+2]:roles[i+1] for i in range(len(TEXT)-1)},
               observed_gaps=dict(actual),pauses={k:int(np.rint(np.median(v))) for k,v in pool.items()},
               reference_roles=selected,refs_sha256=sha(ref_file),base_profile=sha(PRIOR/"profile.json"),
               prior_prediction=meta["sha256"]["page"],traces=[sha(LAB/f"observed-{n}.npz") for n in (1,2)])
    save_json(LAB/"profile.json",patch,keep=True)


if __name__=="__main__":
    fit()
