"""Evaluate the updated numbered formula, then save the next handwritten percentage prediction."""
from datetime import datetime, timedelta, timezone
import json
from shutil import copyfile

import cv2
from PIL import Image
from expression_measure import save_score
from expression_result import crop_on_photo
from extended_ink import SAMPLES
from generate_text import one_page
from ink_samples import OLD, ROOT, STUDY, attenuation, crop_ink
from numbered_measure import DIGEST, LAB, NEXT_DIR, NEXT_TEXT, TEXT, scored, verify_blind
from old_symbols import selected_ink
from operator_study import PAPER, save_json
from paper_render import OUT, mask_data
from round2_freeze import dump_trace, sha
from round3_score import load_trace
from set_measure import observed_rows
from set_result import NEXT_SEED, fit, montage

GRID=OUT/"带圈序号集合式五遍亲笔与预测对照.png"
PAGE=OUT/"带圈序号集合式校准后信纸试写.png"
PERCENT_DIR=LAB.parent/"percent-comparison-blind-v2"
PERCENT_TEXT="② 25%≤50%"
PERCENT_SEED=2026113022
PERCENT_PREVIEW=OUT/"百分数不等式试写预测.png"


def recover_marker_two():
    # This complete one-stroke ② sits above the rule in the user's third probability page.
    source=OLD/"prob-3.png";box=[390,593,447,657];baseline=647
    field=attenuation(Image.open(source))
    patch=selected_ink(field,box,[(413,604)])
    ink,bounds=crop_ink(patch,(0,0,patch.shape[1],patch.shape[0]))
    assert all((bounds[0]>0,bounds[1]>0,bounds[2]<patch.shape[1],bounds[3]<patch.shape[0])),bounds
    native=[value+box[i%2] for i,value in enumerate(bounds)]
    scale=.72
    glyph=cv2.resize(ink,(round(ink.shape[1]*scale),round(ink.shape[0]*scale)),interpolation=cv2.INTER_AREA)
    bundle=dict(bank={"②":[mask_data(glyph)]},bottom={"②":[round((native[3]-baseline)*scale)]},
                provenance=dict(source=str(source.relative_to(ROOT)),sha256=sha(source),crop=box,
                                ink_box=native,scale=scale,baseline=baseline))
    save_json(LAB/"markers.json",bundle,keep=True)


def freeze_percent():
    PERCENT_DIR.mkdir(exist_ok=True)
    manifest=PERCENT_DIR/"prediction.json";full=PERCENT_DIR/"full.png";trace=PERCENT_DIR/"glyphs.npz"
    if manifest.is_file():
        record=json.loads(manifest.read_text(encoding="utf8"))
        assert record["text"]==PERCENT_TEXT and record["seed"]==PERCENT_SEED
        assert [sha(p) for p in (full,trace,PERCENT_PREVIEW)]==[record[k] for k in ("full","trace","close")]
        return record
    marks=[]
    one_page(PERCENT_TEXT,PERCENT_SEED,full,trace=marks,revision=10,paper_name="operators")
    assert "".join(p[0] for p in marks)==PERCENT_TEXT.replace(" ","")
    dump_trace(trace,marks);photo=crop_on_photo(full,marks,PERCENT_PREVIEW)
    sources=[ROOT/"extended_ink.py",ROOT/"generate_text.py",LAB/"profile.json",LAB/"markers.json",SAMPLES,STUDY/"browser-bank.json",PAPER]
    (PERCENT_DIR/"source").mkdir(exist_ok=True)
    for p in sources[:2]:copyfile(p,PERCENT_DIR/"source"/p.name)
    record=dict(created=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),text=PERCENT_TEXT,
                seed=PERCENT_SEED,full=sha(full),trace=sha(trace),close=sha(PERCENT_PREVIEW),edit=photo,
                inputs={str(p.relative_to(ROOT)):sha(p) for p in sources},
                protocol="Compare item ② to the first digit, the two percent signs and the height and spacing of ≤. Score before fitting on the supplied repeats.")
    save_json(manifest,record,keep=True)
    return record


def main():
    front=verify_blind();blinded=json.loads((LAB/"blind.json").read_text(encoding="utf8"))
    assert front["full"]==blinded["frozen_sha256"] and sha(LAB/"observed.npz")==blinded["trace"]
    rows=observed_rows(LAB,TEXT)
    profile=fit(rows[:2],directory=LAB,photo_sha=DIGEST,numbered=True)
    recover_marker_two()
    before=load_trace(NEXT_DIR/"glyphs.npz");after=[]
    one_page(NEXT_TEXT,NEXT_SEED,PAGE,trace=after,revision=10,paper_name="operators")
    dump_trace(LAB/"adapted.npz",after);photo=crop_on_photo(PAGE,after,LAB/"adapted-close.png")
    pre,post=scored(before,rows[2:]),scored(after,rows[2:])
    result=dict(used=[1,2],held=[3,4,5],glyphs_tested=30,gaps_tested=27,
                before=pre,after=post,photo=photo,profile_sha256=sha(LAB/"profile.json"))
    save_score(LAB/"holdout.json",result)
    montage(before,after,rows,numbered=True,path=GRID)
    print("rule",profile["marker_gap"],profile["rhs_band_gap"],profile["rhs_insets"])
    print("held",pre["errors"],post["errors"])
    print("width",pre["pred"]["width"],post["pred"]["width"],"sample",post["marker_and_letters"]["prediction"])
    info=freeze_percent();print("next",info["text"],info["created"],info["full"])


if __name__=="__main__":main()
