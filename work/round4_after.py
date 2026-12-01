"""Check the updated renderer against the three repetitions excluded from fitting."""
import json
import numpy as np
from PIL import Image
from generate_text import one_page
from ink_samples import STUDY
from optical_spacing import read_rules, target_gaps
from paper_render import OUT, projected_ink, render
from round2_freeze import dump_trace, sha
from round4_extract import extract
from round4_measure import compare, get_controls, layout
from round4_prediction import TEXT, SEED
from round4_register import LAB

SAMPLE = OUT / "第四轮校距后信纸试写.png"


def evaluate():
    rules = read_rules()
    assert rules["blind_sha256"] == sha(LAB / "blind-results.json")
    assert rules["training_rows"] == [1, 2]
    before = get_controls()["current"]
    after = []
    one_page(TEXT, SEED, SAMPLE, trace=after,revision=4)
    targets = target_gaps(list(TEXT), rules)
    old_edges, new_edges = layout(before)["edge"], layout(after)["edge"]
    for i, ((ch, mask, box), (c, m, b)) in enumerate(zip(after, before)):
        assert ch == c and np.array_equal(mask, m) and box[1::2] == b[1::2]
        if i:
            assert new_edges[i-1] == (old_edges[i-1] if targets[i] is None else targets[i])
    dump_trace(LAB / "calibrated-glyphs.npz", after)
    g=json.loads((STUDY/"scene.json").read_text(encoding="utf8"))["geometry"]
    plane=np.zeros((g["uv_height"]+1,g["uv_width"]+1),np.float32)
    for _,a,(x,y,r,b) in after:
        region=plane[y:b,x:r]
        np.maximum(region,a,out=region)
    mapped=projected_ink(plane,g)
    photo=Image.open(STUDY/"paper-input.jpg").convert("RGB")
    img=np.asarray(Image.open(SAMPLE))
    assert np.array_equal(img,np.asarray(render(photo,mapped,g)))
    changed=np.any(img!=np.asarray(photo),axis=2)
    assert changed.sum()>1800 and not (changed & (mapped==0)).any()
    rows=extract([2,3,4])
    report={"training_rows":[1,2],"test_rows":[3,4,5],"blind_sha256":rules["blind_sha256"],
            "image_sha256":sha(SAMPLE),"ink_changed_pixels":int(changed.sum()),
            "before":compare(before,rows),"after":compare(after,rows)}
    (LAB/"adapted-results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    for tag in ("before","after"):
        s=report[tag]
        print(tag,'width',s["layout"]["width"],{k:round(s[k],3) for k in ("mean_shape","center_mae","edge_mae","width_mae")})
    print('paper',report['ink_changed_pixels'],'ink pixels, no changes outside ink')


if __name__=="__main__":
    evaluate()
