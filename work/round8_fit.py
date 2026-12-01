"""Learn only from the first two lines and the pre-existing prediction."""
from collections import defaultdict
import numpy as np

from paper_render import mask_data
from round8_study import LAB, OBSERVED, PITCH, clear, layout, load_trace, save_json, sealed, sha


def fit():
    meta, predicted = sealed()
    prior = layout(predicted[:len(OBSERVED)], PITCH)["gaps"]
    roles = [f"{ch}{i+1}" for i,ch in enumerate(OBSERVED)]
    forms = {}; before = {}; after = {}; gaps = defaultdict(list)
    for n in (1, 2):
        row = load_trace(LAB/f"observed-{n}.npz")
        assert "".join(e[0] for e in row)==OBSERVED
        measured = layout(row, n*PITCH)
        for i,(ch,alpha,box) in enumerate(row):
            if not clear(i,n):
                continue
            f = forms.setdefault(roles[i], dict(char=ch,bank=[],bottom=[],sources=[]))
            f["bank"].append(mask_data(alpha))
            f["bottom"].append(box[3]-n*PITCH)
            f["sources"].append(dict(line=n,index=i,box=box))
            if i>0:
                after[OBSERVED[i-1:i+1]]=roles[i]
            if i+1<len(row):
                pair=OBSERVED[i:i+2]
                before[pair]=roles[i]
                if clear(i+1,n):
                    gaps[pair].append(measured["gaps"][i])
    # Count the existing prediction as one observation to moderate a two-line fit.
    fitted={key:int(np.rint(np.mean([prior[OBSERVED.index(key)],*vals]))) for key,vals in gaps.items()}
    result=dict(train=[1,2],forms=forms,after=after,before=before,gaps=fitted,observed_gaps=dict(gaps),
                prior=meta["paper_sha256"],train_traces=[sha(LAB/f"observed-{n}.npz") for n in (1,2)])
    assert sum(len(f["bank"]) for f in forms.values())==26
    save_json(LAB/"profile.json",result,keep=True)


if __name__=="__main__":
    fit()
