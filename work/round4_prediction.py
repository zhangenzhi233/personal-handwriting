"""Freeze two existing model revisions on a new word order before receiving the handwriting."""
from datetime import datetime, timedelta, timezone
import json
from shutil import copyfile

import numpy as np
from PIL import Image

from generate_text import current_profile, load_assets, one_page, tokenize
from ink_samples import ROOT, STUDY
from paper_render import OUT, projected_ink, render
from round2_freeze import dump_trace, sha
from round3_score import ink_box


TEXT = "小车过了白线，慢慢驶向路灯"
SEED = 2026113004
LAB = ROOT / "round4-blind"
DELIVERY = OUT / "第四轮试写预测.png"


def make_prediction(tag, revision, paper, geometry):
    page = LAB / (tag + ".png")
    trace_path = LAB / (tag + "-glyphs.npz")
    glyphs = []
    one_page(TEXT, SEED, page, trace=glyphs, revision=revision)
    assert "".join(c for c, _, _ in glyphs) == TEXT
    dump_trace(trace_path, glyphs)
    plane = np.zeros((geometry["uv_height"] + 1, geometry["uv_width"] + 1), np.float32)
    for _, mask, (x, y, right, bottom) in glyphs:
        area = plane[y:bottom, x:right]
        np.maximum(area, mask, out=area)
    projected = projected_ink(plane, geometry)
    with Image.open(page) as img:
        pixels = np.asarray(img.convert("RGB"))
        assert img.size == (1280, 1706)
        assert np.array_equal(pixels, np.asarray(render(paper, projected, geometry)))
        changed = np.any(pixels != np.asarray(paper), axis=2)
        assert int(changed.sum()) > 2000 and not (changed & (projected == 0)).any()
        if tag == "current":
            yy, xx = np.where(changed)
            img.crop((xx.min()-17, yy.min()-12, xx.max()+18, yy.max()+13)).save(LAB/"preview.png")

    boxes = [ink_box(token) for token in glyphs]
    centers = [(b[0] + b[2]) / 2 for b in boxes]
    slow = [mask for c, mask, box in glyphs if c == "慢"]
    if tag == "current":
        assert len(slow) == 2 and not np.array_equal(*slow)
    return {"file": page.name, "sha256": sha(page), "trace": trace_path.name, "trace_sha256": sha(trace_path),
            "glyph_ink_boxes": boxes, "signed_edge_gaps": [b[0]-a[2] for a,b in zip(boxes, boxes[1:])],
            "center_pitches": np.diff(centers).tolist(), "width": max(b[2] for b in boxes)-min(b[0] for b in boxes),
            "median_han_height": float(np.median([b[3]-b[1] for (c,_,_),b in zip(glyphs, boxes) if c != "，"])),
            "identical_adjacent_slow": bool(np.array_equal(*slow))}


def main():
    LAB.mkdir(exist_ok=True)
    record = LAB / "predictions.json"
    if not record.exists():
        profile = current_profile()
        assets = load_assets(profile)
        assert all(c in assets["bank"] for c in TEXT)
        assert tokenize(TEXT, profile["joined"]) == list(TEXT)
        paper = Image.open(STUDY / "paper-input.jpg").convert("RGB")
        geo = json.loads((STUDY / "scene.json").read_text(encoding="utf8"))["geometry"]
        previous = json.loads((ROOT/"round3-blind"/"prediction.json").read_text(encoding="utf8"))
        inputs = list(previous["input_sha256"])+["round3/profile.json"]
        controls = {tag: make_prediction(tag, version, paper, geo)
                    for tag, version in (("prior", 2), ("current", 3))}
        assert controls["prior"]["sha256"] != controls["current"]["sha256"]
        spec = {"created": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
                "text": TEXT, "seed": SEED, "controls": controls, "input_sha256": {p:sha(ROOT/p) for p in inputs},
                "protocol": "Score both locked predictions against all five authentic rows before any new calibration. Compare the same 12 Han positions, preserving the two occurrences of 慢. Measure the signed ink-edge gaps, center distances and full row width. Report the comma separately when its edges can be resolved. Normalize by median Han height if the sheet scale differs. Evaluate 过了, comma→慢, 慢慢, 驶向 and sentence-final 灯 and the human-to-human distances. Record ambiguous marks before scoring."}
        with record.open("x", encoding="utf8") as stream:
            json.dump(spec, stream, ensure_ascii=False, indent=2)
    spec = json.loads(record.read_text(encoding="utf8"))
    assert spec["text"] == TEXT and spec["seed"] == SEED
    for info in spec["controls"].values():
        assert sha(LAB/info["file"]) == info["sha256"] and sha(LAB/info["trace"]) == info["trace_sha256"]
    current = spec["controls"]["current"]
    if not DELIVERY.exists():
        copyfile(LAB/current["file"], DELIVERY)
    assert sha(DELIVERY) == current["sha256"]
    print(spec["created"], current["sha256"], "paper width", current["width"])


if __name__ == "__main__":
    main()
