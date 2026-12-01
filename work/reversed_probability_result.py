"""Calibrate the B-first pair from two real rows and score the last three once."""
import json
from shutil import copyfile

import cv2

from expression_measure import save_score
from expression_result import crop_on_photo
from generate_text import one_page
from paper_render import OUT
from probability_measure import readings, score
from probability_result import fit, montage
from reversed_probability_measure import ACTUAL_TEXT, BLIND, DIGEST, LAB, PROMPT, SEED, UNITS, verify_prior
from round2_freeze import dump_trace, sha
from round3_score import load_trace
from round6_prediction import LAB as CHINESE, freeze as check_chinese
from set_measure import observed_rows

GRID=OUT/"换序概率式五遍亲笔与预测对照.png"
PAGE=OUT/"换序概率式留白校准后信纸试写.png"
CHINESE_PREVIEW=OUT/"桥边与信号灯试写局部.png"


def main():
    cv2.setNumThreads(2)
    fixed=verify_prior()
    blind=json.loads((LAB/"blind.json").read_text(encoding="utf8"))
    assert blind["photo_sha256"]==DIGEST and blind["original"]==fixed["full"]
    assert blind["observed"]==sha(LAB/"observed.npz")
    real=observed_rows(LAB,UNITS)
    fit(real[:2],directory=LAB,photo_sha=DIGEST,contact="row 2 right P(A) is one connected mark at native attenuation 0.30; full notation preserved")
    original=load_trace(BLIND/"glyphs.npz");control=load_trace(LAB/"control.npz")
    calibrated=[];one_page(ACTUAL_TEXT,SEED,PAGE,trace=calibrated,revision=14,paper_name="operators")
    assert tuple(c for c,_,_ in calibrated)==UNITS
    dump_trace(LAB/"adapted.npz",calibrated)
    print_photo=crop_on_photo(PAGE,calibrated,LAB/"adapted-close.png")
    comparison={key:score(row,real[2:]) for key,row in (("sealed",original),("control",control),("after",calibrated))}
    comma_checks={}
    for name,punctuation in (("chinese","，"),("ascii",",")):
        explicit=[];full=LAB/(name+"-comma.png")
        one_page(PROMPT.replace("，",punctuation),SEED,full,trace=explicit,revision=14,paper_name="operators")
        assert [c for c,_,_ in explicit]==[*UNITS[:4],punctuation,*UNITS[4:]]
        comma_checks[name]=crop_on_photo(full,explicit,LAB/(name+"-comma-close.png"))
    save_score(LAB/"holdout.json",dict(train=[1,2],held=[3,4,5],held_groups=24,held_inside_gaps=18,
        held_separators=3,photo=print_photo,explicit_commas=comma_checks,profile_sha256=sha(LAB/"profile.json"),**comparison))
    montage(original,control,calibrated,real,output=GRID,title="P(B) 换到行首后，五遍亲笔的字形与留白")
    check_chinese()
    copyfile(CHINESE/"preview.png",CHINESE_PREVIEW)
    for key,value in comparison.items():print(key,value["errors"])
    after=readings(calibrated)
    print("After",[(k,after[k]) for k in ("between","notation_width","relative_right_base","width")])


if __name__=="__main__":main()
