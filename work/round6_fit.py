"""Store two true forms of each newly photographed Han and their measured context."""
from collections import defaultdict
import json
from math import floor

import numpy as np

from operator_study import save_json
from paper_render import mask_data
from probe_styles import thin
from round2_freeze import sha
from round6_measure import COMMA, LAB, layout, real_rows
from round6_prediction import TEXT, UNSAMPLED
from write_chinese import sample_view


def fit():
    blind=json.loads((LAB/"blind.json").read_text(encoding="utf8"))
    assert sha(LAB/"observed.npz")==blind["observed"]
    rows=real_rows()[:2]
    samples=defaultdict(list);bottom=defaultdict(list);refs=defaultdict(list);observed=[]
    for row in rows:
        m=layout(row)
        for i,(c,a,box) in enumerate(row):
            if c in UNSAMPLED:
                samples[c].append(mask_data(a))
                bottom[c].append(int(np.rint(box[3]-m["bases"][int(i>COMMA)])))
                refs[c].append(1-thin(sample_view(a)).astype(np.float32))
        observed.append(m)
    def stat(values,variant):
        value=np.median(values) if variant is None else values[variant]
        return floor(float(value)+.5)
    styles=[]
    for variant in (None,0,1):
        pairs={}
        for i,(a,b) in enumerate(zip(TEXT,TEXT[1:])):
            if "，" not in (a,b) and (a in UNSAMPLED or b in UNSAMPLED):
                pairs[a+b]=stat([m["gaps"][i] for m in observed],variant)
        context=TEXT[COMMA-1:COMMA+2]
        pauses=[stat([m["pause"][j] for m in observed],variant) for j in (0,1)]
        styles.append({"pairs":pairs,"pauses":{context:pauses},"clause_lift":{context:stat([m["lift"] for m in observed],variant)}})
    assert list(samples)==list(UNSAMPLED) and all(len(v)==2 for v in samples.values())
    refpath=LAB/"recent-refs.npz"
    chars=np.array(list(UNSAMPLED));mat=np.stack([refs[c] for c in chars])
    assert mat.shape==(6,2,64,64)
    if refpath.exists():
        with np.load(refpath) as old:assert np.array_equal(old["chars"],chars) and np.array_equal(old["refs"],mat)
    else:np.savez_compressed(refpath,chars=chars,refs=mat)
    save_json(LAB/"profile.json",dict(training_rows=[1,2],chars=list(UNSAMPLED),bank=dict(samples),
        bottom=dict(bottom),styles=styles,style_references_sha256=sha(refpath),photo=blind["source"]),keep=True)


if __name__=="__main__":fit()
