"""First predictions of four operators, assembled only from strokes in the user's photographs."""
from base64 import b64decode
from io import BytesIO
from shutil import copyfile
from datetime import datetime,timezone,timedelta
import json
import cv2
import numpy as np
from PIL import Image
from experiment import bound_mask
from generate_text import current_profile,load_assets,one_page
from ink_samples import OLD,STUDY,ROOT,attenuation,crop_ink
from old_symbols import selected_ink,DIR
from paper_render import OUT,mask_data
from round2_freeze import dump_trace,sha

OPERATORS="±≠×÷"
TEXT="+  ±  =  ≠  ×  ÷"
SEED=2026113008
BANK=DIR/"constructed.json"
LAB=DIR/"operators-blind"
DELIVERY=OUT/"运算符亲笔笔画预测.png"


def read_mask(blob):
    return np.asarray(Image.open(BytesIO(b64decode(blob))).convert("L"),np.float32)/255


def fit(a,w,h):
    return cv2.resize(a,(int(w),int(h)),interpolation=cv2.INTER_AREA if w<=a.shape[1] and h<=a.shape[0] else cv2.INTER_LINEAR)


def mount(w,h,parts):
    plane=np.zeros((h,w),np.float32)
    for a,x,y in parts:
        region=plane[y:y+a.shape[0],x:x+a.shape[1]]
        np.maximum(region,a,out=region)
    return plane


def upper_dot(a):
    n,labels,stats,cent=cv2.connectedComponentsWithStats(np.uint8(a>.16),8)
    ids=[j for j in range(1,n) if stats[j,cv2.CC_STAT_AREA]>=2 and cent[j][1]<a.shape[0]*.52]
    k=min(ids,key=lambda j:cent[j][1])
    keep=cv2.dilate(np.uint8(labels==k),np.ones((3,3),np.uint8));part=a*keep
    l,t,r,b=bound_mask(part)
    return part[t:b,l:r]


def build_masks():
    core=load_assets(current_profile(4))["bank"]
    old=json.loads((DIR/"old-samples.json").read_text(encoding="utf8"))["bank"]
    plus=read_mask(old["+"][0]);minus=read_mask(old["−"][0])
    field=attenuation(Image.open(OLD/"prob-4.png"))
    slants=[]
    for box,anchor in [((264,308,302,348),(286,333)),((747,309,791,349),(770,332))]:
        patch=selected_ink(field,box,[anchor])
        a,_=crop_ink(patch,(0,0,patch.shape[1],patch.shape[0]))
        slants.append(a)
    bank={c:[] for c in OPERATORS}
    for n in range(2):
        bar=fit(minus,21+n,3);upright=fit(plus,17+n,18+n)
        pm=mount(26,29,[(upright,4,1),(bar,2,23)])
        eq=fit(read_mask(core["="][n]),23,13)
        cross=fit(slants[n],16+n,25)
        ne=mount(27,29,[(eq,2,9),(cross,5,2)])
        sl=fit(slants[n],20+n,21)
        back=np.fliplr(fit(slants[1-n],20+n,21))
        times=mount(25,25,[(sl,2,2),(back,2,2)])
        d1=fit(upper_dot(read_mask(core[";"][n])),3,3)
        d2=fit(upper_dot(read_mask(core[";"][n+2])),3,3)
        divide=mount(26,24,[(bar,2,10),(d1,12+n,3),(d2,10+n,18)])
        for c,a in zip(OPERATORS,(pm,ne,times,divide)):bank[c].append(mask_data(a))
    result={"bank":bank,"bottom":{c:[-4,-4] for c in OPERATORS},
            "source":"Plus and minus traces from prob-2, two diagonals isolated from percent signs in prob-4, equality signs and upper semicolon dots from the user's coding samples. Components placed by rule; operator forms are predictions."}
    BANK.write_text(json.dumps(result,ensure_ascii=False,separators=(",",":")),encoding="utf8")


def freeze():
    LAB.mkdir(exist_ok=True)
    manifest=LAB/"prediction.json";png=LAB/"full.png";trace=LAB/"glyphs.npz";detail=LAB/"preview.png"
    if not manifest.exists():
        build_masks();glyphs=[];one_page(TEXT,SEED,png,trace=glyphs,revision=5)
        assert "".join(c for c,_,_ in glyphs)=="+±=≠×÷"
        dump_trace(trace,glyphs)
        with Image.open(png) as im,Image.open(STUDY/"paper-input.jpg") as paper:
            y,x=np.where(np.any(np.asarray(im)!=np.asarray(paper.convert("RGB")),axis=2))
            im.crop((x.min()-18,y.min()-15,x.max()+19,y.max()+16)).save(detail)
        record={"created":datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),"text":TEXT,"seed":SEED,
                "known":["+","="],"assembled":list(OPERATORS),"bank":sha(BANK),"trace":sha(trace),"full":sha(png),"preview":sha(detail),
                "sources":{p:sha(ROOT/p) for p in ["symbols/old-samples.json","originals/prob-4.png","study/browser-bank.json","symbol_prediction.py"]}}
        with manifest.open("x",encoding="utf8") as fp:json.dump(record,fp,ensure_ascii=False,indent=2)
    record=json.loads(manifest.read_text(encoding="utf8"))
    assert sha(BANK)==record["bank"] and sha(trace)==record["trace"] and sha(png)==record["full"] and sha(detail)==record["preview"]
    if not DELIVERY.is_file():copyfile(detail,DELIVERY)
    assert sha(DELIVERY)==record["preview"]
    print(record["created"],record["assembled"],record["preview"])


if __name__=="__main__":freeze()
