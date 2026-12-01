"""Save the single third-round prediction and its paper-plane ink coordinates."""
from datetime import datetime, timedelta, timezone
import json
from shutil import copyfile

import numpy as np
from PIL import Image

from experiment import bound_mask
from generate_text import one_page
from ink_samples import ROOT, STUDY
from paper_render import OUT, projected_ink, render
from round2_freeze import dump_trace, sha


TEXT = "小车慢慢驶过白线，停在路灯旁"
SEED = 20261130
DIRECTORY = ROOT / "round3-blind"
DELIVERY = OUT / "第三轮试写预测.png"


def main():
    DIRECTORY.mkdir(exist_ok=True)
    record = DIRECTORY / "prediction.json"
    page = DIRECTORY / "prediction.png"
    if record.exists():
        meta = json.loads(record.read_text(encoding="utf8"))
        assert sha(page) == meta["image_sha256"]
        assert meta["text"] == TEXT and meta["seed"] == SEED
        if not DELIVERY.exists():
            copyfile(page, DELIVERY)
        assert sha(DELIVERY) == meta["image_sha256"]
        print("已核对原先封存的预测", DELIVERY)
        return

    glyphs = []
    one_page(TEXT, SEED, page, trace=glyphs)
    assert "".join(token for token, _, _ in glyphs) == TEXT
    trace_file = DIRECTORY / "glyphs.npz"
    dump_trace(trace_file, glyphs)
    geometry = json.loads((STUDY / "scene.json").read_text(encoding="utf8"))["geometry"]
    plane = np.zeros((geometry["uv_height"]+1, geometry["uv_width"]+1), np.float32)
    boxes = []
    for token, ink, (x,y,right,bottom) in glyphs:
        l,t,r,b = bound_mask(ink)
        boxes.append([x+l,y+t,x+r,y+b])
        region = plane[y:bottom,x:right]
        np.maximum(region, ink, out=region)

    blank = Image.open(STUDY / "paper-input.jpg").convert("RGB")
    projected = projected_ink(plane, geometry)
    with Image.open(page) as image:
        assert image.size == (1280,1706)
        px = np.asarray(image.convert("RGB"))
        assert np.array_equal(px, np.asarray(render(blank, projected, geometry)))
        changed = np.any(px != np.asarray(blank), axis=2)
        assert int(changed.sum()) > 2000 and not np.any(changed & (projected == 0))
        yy,xx = np.where(changed)
        preview = image.crop((xx.min()-20,yy.min()-18,xx.max()+21,yy.max()+19))
        preview.save(DIRECTORY / "closeup.png")
    heights = [b[3]-b[1] for c,b in zip(TEXT,boxes) if c != "，"]
    center = [(b[0]+b[2])/2 for b in boxes]
    inputs = ["generate_text.py","chinese_trial.py","ink_samples.py","paper_render.py",
              "experiment.py","write_chinese.py","model/sdt.py","model/checkpoint-iter199999.pth",
              "model/chars.txt","model/content.npz","study/style-input.npz","study/browser-bank.json",
              "study/scene.json","study/paper-input.jpg","round2/profile.json","round2/recent-refs.npz"]
    meta = {
        "created": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "text": TEXT, "seed": SEED, "image_sha256": sha(page), "trace_sha256": sha(trace_file),
        "supported_by_personal_samples": "小车白线停在", "style_inferred": "慢驶过路灯旁",
        "glyph_boxes_ink": boxes, "han_height_median": float(np.median(heights)),
        "signed_edge_gaps": [b[0]-a[2] for a,b in zip(boxes,boxes[1:])],
        "center_pitch": np.diff(center).tolist(), "line_span": max(b[2] for b in boxes)-min(b[0] for b in boxes),
        "changed_pixels": int(changed.sum()), "input_sha256": {k:sha(ROOT/k) for k in inputs},
        "evaluation": "Compare this unchanged prediction with all five new lines before any fitting. "
                      "Score the 13 Han positions separately, including the two adjacent 慢. "
                      "Compare signed edge gaps, center pitches (also normalized by row median Han height), "
                      "comma neighbors, and full ink span on registered paper. Compare the writer's five repeats to each other."
    }
    with record.open("x",encoding="utf8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    copyfile(page, DELIVERY)
    assert sha(DELIVERY) == meta["image_sha256"]
    print(meta["created"],meta["image_sha256"],"tokens",len(glyphs),"line span",meta["line_span"])

if __name__ == "__main__":
    main()
