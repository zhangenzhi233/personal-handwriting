"""Seal the two spacing revisions before receiving the next handwritten repetitions."""
import json
from datetime import datetime, timezone, timedelta
from shutil import copyfile
import numpy as np
from PIL import Image
from generate_text import current_profile, one_page, tokenize
from ink_samples import ROOT
from paper_render import OUT
from round2_freeze import dump_trace, sha
from round3_score import ink_box, load_trace

TEXT = "小车驶过了白线，慢慢停在路灯旁"
SEED = 2026113005
LAB = ROOT / "round5-blind"
DELIVERY = OUT / "第五轮试写预测.png"


def main():
    LAB.mkdir(exist_ok=True)
    manifest = LAB / "predictions.json"
    if not manifest.exists():
        controls = {}
        for label,revision in [("prior",3),("current",4)]:
            page,trace = LAB/(label+".png"),LAB/(label+"-glyphs.npz")
            chars = []
            one_page(TEXT, SEED, page, trace=chars, revision=revision)
            assert "".join(c for c,_,_ in chars)==TEXT
            assert tokenize(TEXT,current_profile(revision)["joined"]).count("驶过")==1
            dump_trace(trace,chars)
            boxes=[ink_box(entry) for entry in chars]
            controls[label]={"revision":revision,"file":page.name,"sha256":sha(page),
                             "trace":trace.name,"trace_sha256":sha(trace),"boxes":boxes,
                             "width":max(b[2] for b in boxes)-min(b[0] for b in boxes),
                             "edge":[b[0]-a[2] for a,b in zip(boxes,boxes[1:])]}
        v3, v4=[load_trace(LAB/controls[k]["trace"]) for k in ("prior","current")]
        assert all(np.array_equal(a[1],b[1]) and a[2][1::2]==b[2][1::2] for a,b in zip(v3,v4))
        assert controls["prior"]["sha256"]!=controls["current"]["sha256"]
        prior=json.loads((ROOT/"round4-blind"/"predictions.json").read_text(encoding="utf8"))
        inputs=set(prior["input_sha256"])|{"optical_spacing.py","round4/spacing.json","experiment.py"}
        record={"created":datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
                "text":TEXT,"seed":SEED,"controls":controls,"input_sha256":{p:sha(ROOT/p) for p in sorted(inputs)},
                "protocol":"Compare both as saved against all five real lines. Inspect the internal spacing of 驶过, the next gap 过了, both sides of the comma after seven Han, and 慢慢 followed by 停. Compute all unambiguous Han contours, adjacent centers and signed edge gaps, full width and the difference in clause medians of the ink bottoms. Mark corrections or ambiguous ownership before scoring."}
        with manifest.open("x",encoding="utf8") as stream:
            json.dump(record,stream,indent=2,ensure_ascii=False)
    record=json.loads(manifest.read_text(encoding="utf8"))
    assert record["text"]==TEXT and record["seed"]==SEED
    for control in record["controls"].values():
        assert sha(LAB/control["file"])==control["sha256"] and sha(LAB/control["trace"])==control["trace_sha256"]
        assert Image.open(LAB/control["file"]).size==(1280,1706)
    current=record["controls"]["current"]
    if not DELIVERY.exists():
        copyfile(LAB/current["file"],DELIVERY)
    assert sha(DELIVERY)==current["sha256"]
    comma = TEXT.index("，")
    assert current["edge"][TEXT.index("过")] == 9 and current["edge"][comma-1:comma+1] == [12,14]
    sources = LAB / "input-hashes.json"
    previous = json.loads((ROOT/"round4-blind"/"predictions.json").read_text(encoding="utf8"))
    paths = [*previous["input_sha256"],"optical_spacing.py","round4/spacing.json"]
    if not sources.exists():
        with sources.open("x",encoding="utf8") as stream:
            json.dump({"manifest_sha256":sha(manifest),"files":{p:sha(ROOT/p) for p in paths}},
                      stream,ensure_ascii=False,indent=2)
    snapshot=json.loads(sources.read_text(encoding="utf8"))
    assert snapshot["manifest_sha256"]==sha(manifest)
    for relative, digest in snapshot["files"].items():
        archived = ROOT / "round5" / "v4-source" / relative
        candidates = (ROOT / relative, archived)
        assert any(path.is_file() and sha(path) == digest for path in candidates), relative
    with Image.open(DELIVERY) as page, Image.open(ROOT/"study"/"paper-input.jpg") as photo:
        writing=np.any(np.asarray(page.convert("RGB"))!=np.asarray(photo.convert("RGB")),axis=2)
        ys,xs=np.where(writing)
        page.crop((xs.min()-15,ys.min()-15,xs.max()+16,ys.max()+16)).save(LAB/"preview.png")
    print(record["created"],[(k,q["width"]) for k,q in record["controls"].items()],current["sha256"])


if __name__=="__main__":
    main()
