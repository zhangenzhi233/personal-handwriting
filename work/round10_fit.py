"""Fit the new photographed forms and spacing using only repetitions one and two."""
from collections import defaultdict

import numpy as np

from handwriting_context import paper_window
from paper_render import mask_data
from round7_fit import style_view
from round9_fit import contexts
from round10_study import LAB, PITCH, ROOT, TEXT, clear, layout, observed, save_json, sealed, sha


def fit():
    meta,pred=sealed()
    prior=layout(pred[:len(TEXT)],PITCH)
    roles=[f"r10/{i+1}-{c}" for i,c in enumerate(TEXT)]
    forms={};observations=defaultdict(list)
    flash=dict(bank=[],bottom=[],sources=[]);ref_masks=[];ref_sources=[]
    for n in (1,2):
        row=observed(n);m=layout(row,n*PITCH)
        for i,(c,mask,box) in enumerate(row):
            if not clear(n,i):continue
            record=forms.setdefault(roles[i],dict(char=c,bank=[],bottom=[],sources=[]))
            png=mask_data(mask);offset=box[3]-n*PITCH
            source=dict(round=10,line=n,paper_line=n,index=i,box=box)
            record["bank"].append(png);record["bottom"].append(offset);record["sources"].append(source)
            if c=="闪":
                flash["bank"].append(png);flash["bottom"].append(offset);flash["sources"].append(source)
                if len(ref_masks)<n:
                    ref_masks.append(style_view(mask));ref_sources.append(source)
            if i and clear(n,i-1):observations[i].append(m["gaps"][i-1])
    assert len(forms)==len(TEXT) and len(set(flash["bank"]))==3 and len(ref_masks)==2
    windows={k:{} for k in ("center","left","right")}
    contexts(TEXT,roles,windows)
    windows["wide"]={paper_window(TEXT,i,2):key for i,key in enumerate(roles)}
    estimates={i:int(np.rint(np.median([prior["gaps"][i-1],*vals]))) for i,vals in observations.items()}
    gaps={TEXT[i-1:i+1]:v for i,v in estimates.items()}
    local={paper_window(TEXT,i,1):v for i,v in estimates.items()}
    ref_file=LAB/"component-refs.npz"
    np.savez_compressed(ref_file,闪=np.stack(ref_masks))
    patch=dict(train=[1,2],forms=forms,windows=windows,gaps=gaps,context_gaps=local,
               before={TEXT[i:i+2]:roles[i] for i in range(len(TEXT)-1)},
               after={TEXT[i:i+2]:roles[i+1] for i in range(len(TEXT)-1)},
               measured_han={"闪":flash},observed_gaps={str(k):v for k,v in observations.items()},
               component_targets={"问":"闪"},component_sources=ref_sources,refs_sha256=sha(ref_file),
               prior_prediction=meta["sha256"]["page"],base_profile=sha(ROOT/"round9"/"profile.json"),
               traces=[sha(LAB/f"observed-{n}.npz") for n in (1,2)])
    save_json(LAB/"profile.json",patch,keep=True)


if __name__=="__main__":
    fit()
