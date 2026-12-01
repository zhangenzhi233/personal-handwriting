"""Freeze a sentence containing six characters inferred from style references."""
import json
from datetime import datetime,timezone,timedelta
from shutil import copyfile
from PIL import Image
import numpy as np
from generate_text import one_page, current_profile, load_assets, tokenize
from ink_samples import ROOT,STUDY
from paper_render import OUT
from round2_freeze import dump_trace,sha
from round3_score import ink_box

TEXT="小车停在桥边，前方有信号灯"
UNSAMPLED="桥边方有信号"
SEED=2026113006
LAB=ROOT/"round6-blind"
DELIVERY=OUT/"第六轮生字试写预测.png"


def freeze():
    LAB.mkdir(exist_ok=True)
    page,trace,bank=LAB/"prediction.png",LAB/"glyphs.npz",LAB/"inferred.json"
    manifest=LAB/"prediction.json"
    if not manifest.exists():
        profile=current_profile(4);assets=load_assets(profile)
        chars=tokenize(TEXT,profile["joined"])
        missing=[c for c in chars if c not in assets["bank"]]
        vocab=(ROOT/"model"/"chars.txt").read_text(encoding="utf8")
        assert "".join(missing)==UNSAMPLED and all(c in vocab for c in missing)
        glyphs=[]
        one_page(TEXT,SEED,page,export_missing=bank,trace=glyphs,revision=4)
        inferred=json.loads(bank.read_text(encoding="utf8"))
        assert list(inferred)==missing and all(len(x)==2 for x in inferred.values())
        assert "".join(c for c,_,_ in glyphs)==TEXT
        dump_trace(trace,glyphs)
        inputs=json.loads((ROOT/"round5-blind"/"input-hashes.json").read_text(encoding="utf8"))["files"]
        assert all(sha(ROOT/p)==s for p,s in inputs.items())
        record={"created":datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
                "text":TEXT,"inferred":missing,"model_vocab":len(vocab),"seed":SEED,"revision":4,
                "image_sha256":sha(page),"trace_sha256":sha(trace),"inferred_sha256":sha(bank),
                "input_sha256":inputs,"boxes":[ink_box(entry) for entry in glyphs],
                "protocol":"Score all five against this untouched render. Report six inferred and six reference-backed Han separately, plus human-to-human variation and spacing; punctuation is excluded from shape scoring."}
        with manifest.open("x",encoding="utf8") as f:json.dump(record,f,ensure_ascii=False,indent=2)
    record=json.loads(manifest.read_text(encoding="utf8"))
    assert sha(page)==record["image_sha256"] and sha(trace)==record["trace_sha256"] and sha(bank)==record["inferred_sha256"]
    if not DELIVERY.is_file():copyfile(page,DELIVERY)
    assert sha(DELIVERY)==record["image_sha256"]
    with Image.open(page) as result, Image.open(STUDY/"paper-input.jpg") as photo:
        yrs,xrs=np.where(np.any(np.asarray(photo.convert("RGB"))!=np.asarray(result.convert("RGB")),axis=2))
        assert len(yrs)>1300
        result.crop((xrs.min()-13,yrs.min()-13,xrs.max()+14,yrs.max()+14)).save(LAB/"preview.png")
    print(record["created"],record["inferred"],record["image_sha256"])


if __name__=="__main__":freeze()
