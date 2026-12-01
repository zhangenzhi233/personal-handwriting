"""Read only the five new lower-right repetitions on the recaptured sheet."""
from collections import defaultdict
from itertools import combinations

import cv2
import numpy as np
from PIL import Image, ImageDraw

from experiment import bound_mask, outline_pair, shape_mask
from ink_samples import OLD, ROOT, image_for
from operator_study import save_json
from review_pages import PITCH, W, detect
from round2_extract import curved_seam
from round2_figures import font
from round2_freeze import dump_trace, sha
from round3_score import ink_box, load_trace
from round8_study import PAD, extract_ink, flatten_rules, layout, read, trim_cell
from round9_study import measured_ends, recover_mark
from round10_result import FREEZE, NEXT as TEXT, verify_freeze
from round10_study import correct_horizontal

LAB = ROOT / "round11"
RAW = OLD / "round11-writing.jpg"
FIRST_LINE = 6
LEFT = 464
EXTENT = 464
QUESTION = TEXT.index("问")
FLASH = TEXT.index("闪")
ENDING = TEXT.index("灯")
CUTS = (
    (70,91,125,152,188,216,244,278,313,332,365,388),
    (74,95,130,160,196,228,261,296,322,339,370,395),
    (73,99,133,169,205,236,267,305,337,355,385,411),
    (75,104,137,171,207,238,272,310,347,363,398,422),
    (75,102,140,175,209,239,273,312,350,369,405,431),
)
# These adjoining tips touch, or become inseparable at the blue rule.
# Keep the line image intact. Skip both outer contours in the single-glyph study.
CONTACT = {1: ((0,1),), 2: ((5,6),), 4: ((1,2),)}


def clear(n, i):
    return all(i not in pair for pair in CONTACT.get(n,()))


def base_for(n):
    return (FIRST_LINE + n - 1) * PITCH


def sealed():
    meta = verify_freeze()
    assert meta["sha256"]["page"] == "08c8bfa70b674bf37688633fe0a034857e9bd457f9c933ffa427737675a19f6d"
    return meta, load_trace(FREEZE / "glyphs.npz")


def old_sheet():
    record = read(ROOT / "round10" / "registration.json")
    path = OLD / "round10-writing.jpg"
    assert sha(path) == record["photo"]
    flat, _ = flatten_rules(Image.open(path).convert("RGB"), record["geometry"], np.array(record["tips"]), 12)
    aligned, _ = correct_horizontal(flat, record["alignment"]["matches"])
    return extract_ink(aligned)


def old_landmarks(reference, target, last_old_right=5, last_line=10):
    """Match pieces of the previous photo, within its known written area."""
    matches = []
    for line in range(1, last_line+1):
        base = line * PITCH
        for idx, x in enumerate(range(80, 1031, 39)):
            if line > last_old_right and x > 420:
                break
            l, r, t, b = PAD+x-10, PAD+x+11, base-32, base-3
            patch = reference[t:b, l:r]
            if np.count_nonzero(patch > .29) < 29:
                continue
            window = target[t-6:b+7, l-18:r+19]
            result = cv2.matchTemplate(window, patch, cv2.TM_CCOEFF_NORMED)
            _, score, _, (mx, my) = cv2.minMaxLoc(result)
            if score > .73 and 0 < mx < 36 and 0 < my < 12:
                matches.append(dict(line=line, x=x, dx=mx-18, dy=my-6, correlation=round(score,4),
                                    fit=idx % 3 != 1 and x < 480))
    return matches


def align(flat, reference, last_old_right=5, last_line=10):
    matches = old_landmarks(reference, extract_ink(flat), last_old_right, last_line)
    ratios = []
    for line in range(1, last_line+1):
        anchors = [p for p in matches if p["line"] == line and p["fit"]]
        assert len(anchors) >= 4, (line, anchors)
        u = np.array([p["x"]/W for p in anchors])
        v = np.array([(p["x"]+p["dx"])/W for p in anchors])
        ratios.append(float(np.median(v*(1-u)/(u*(1-v)))))
    yy, xx = np.indices(flat.shape[:2], dtype="f")
    u = (xx-PAD)/W
    rho = np.interp(yy[:,0]/PITCH, np.arange(1,last_line+1), ratios)[:,None]
    mapx = PAD + W*rho*u/(1+(rho-1)*u)
    aligned = cv2.remap(flat, mapx.astype("f"), yy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    alpha = extract_ink(aligned)
    after = old_landmarks(reference, alpha, last_old_right, last_line)
    held = [p for p in after if not p["fit"]]
    right = [p for p in held if p["x"] > 550]
    assert right and len(held) >= 45
    def p90(points):
        return float(np.percentile([np.hypot(p["dx"],p["dy"]) for p in points],90))
    return aligned, alpha, dict(ratios=ratios, before=matches, after=after, holdout=len(held),
                                holdout_p90=p90(held), old_right=len(right), old_right_p90=p90(right))


def prepare():
    LAB.mkdir(exist_ok=True)
    photo = Image.open(RAW).convert("RGB")
    assert photo.size == (1280, 1706)
    geometry = detect(photo, "round11", ((108,293,1191,332),(79,1638,1168,1609)))
    tips = measured_ends(photo, geometry)
    flat, _ = flatten_rules(photo, geometry, np.array(tips), 12)
    flat, alpha, alignment = align(flat, old_sheet())
    Image.fromarray(flat).save(LAB/"registered-photo.png")
    np.savez_compressed(LAB/"ink.npz", alpha=alpha)
    blank = alpha[base_for(5)+14:base_for(5)+PITCH+10, LEFT:LEFT+EXTENT]
    record = dict(photo=sha(RAW), geometry=geometry, tips=tips, alignment=alignment,
                  first_line=FIRST_LINE, blank_core=int(np.count_nonzero(blank>.31)))
    save_json(LAB/"registration.json", record)
    guides(flat,alpha,[base_for(n) for n in range(1,6)],LEFT,EXTENT,LAB/"guides.png")
    print("alignment", geometry["ruler_checks"], geometry["ruler_hold_p90_px"], len(alignment["after"]),
          alignment["holdout"], alignment["holdout_p90"],alignment["old_right_p90"],"blank",record["blank_core"])


def guides(flat,alpha,bases,left,extent,path):
    plot = Image.new("RGB", (2*extent,len(bases)*117),"white")
    draw = ImageDraw.Draw(plot)
    for n,base in enumerate(bases,1):
        top, end = base-48, base+10
        strip = alpha[top:end,left:left+extent]
        view = Image.fromarray(flat[top:end,left:left+extent])
        plot.paste(view.resize((2*extent,94)),(0,(n-1)*117+20))
        for x in range(0,extent,10):
            if x%20==0: draw.text((x*2,(n-1)*117),str(x),font=font(13),fill="#783921")
            draw.line((x*2,(n-1)*117+14,x*2,(n-1)*117+23),fill="#a45d3c")
        xs = np.where(strip.max(axis=0)>.28)[0]
        print(n, [(int(g[0]),int(g[-1])) for g in np.split(xs,np.where(np.diff(xs)>1)[0]+1)])
    plot.save(path)


def extract():
    # A free seam would otherwise assign the left jamb of 问 to the previous 友.
    extract_rows(LAB,TEXT,[base_for(n) for n in range(1,6)],LEFT,EXTENT,CUTS,(29,454),{(4,QUESTION):104})


def extract_rows(lab,text,bases,left,extent,cuts,edges,fixed):
    photo = Image.open(lab/"registered-photo.png").convert("RGB")
    rgb = np.asarray(photo)
    alpha = np.load(lab/"ink.npz")["alpha"]
    seams_image = Image.new("RGB",(2*extent,len(bases)*120),"white")
    charts = Image.new("RGB",(len(text)*68,len(bases)*83),"#f7f7f2")
    labels = ImageDraw.Draw(charts)
    diagnostics = []
    for n, (base, stops) in enumerate(zip(bases,cuts,strict=True),1):
        top = base-48
        strip = alpha[top:base+12,left:left+extent]
        ys = np.arange(len(strip))
        borders = [np.full(len(ys),edges[0]),
                   *[curved_seam(strip.T,np.full(len(ys),c),5) for c in stops],
                   np.full(len(ys),edges[1])]
        for i in range(1,len(text)):
            if (n,i) in fixed:borders[i] = np.broadcast_to(fixed[n,i],ys.shape).astype(int,copy=True)
        assert len(borders)==len(text)+1 and (np.diff(borders,axis=0)>0).all()
        line = photo.crop((left,top,left+extent,base+12))
        draw = ImageDraw.Draw(line)
        row, quality = [], []
        for i, (ch,l,r) in enumerate(zip(text,borders,borders[1:])):
            x0,x1 = int(l.min()),int(r.max())
            cols = np.arange(x0,x1)[None,:]
            part = strip[:,x0:x1]*((cols>=l[:,None]) & (cols<r[:,None]))
            if ch in "，。":recover_mark(part,rgb,top,left+x0,base)
            a,(x,y,xf,yf) = trim_cell(part)
            row.append((ch,a,[left+x0+x-PAD,top+y,left+x0+xf-PAD,top+yf]))
            thumb = image_for(a,1.37)
            charts.paste(thumb,(i*68+(68-thumb.width)//2,(n-1)*83+2))
            labels.text((i*68+34,(n-1)*83+70),ch,font=font(16),anchor="mm",fill="#254334")
            if i < len(text)-1:
                pair = np.minimum(strip[ys,r-1],strip[ys,r])
                quality.append(dict(pair=text[i:i+2], shared=int((pair>.28).sum()),peak=round(float(pair.max()),3)))
                draw.line(list(zip(r.tolist(),ys.tolist())),fill="#bf5934")
        dump_trace(lab/f"observed-{n}.npz",row)
        seams_image.paste(line.resize((2*extent,120),Image.Resampling.NEAREST),(0,(n-1)*120))
        diagnostics.append(quality)
    seams_image.save(lab/"cuts-on-photo.png")
    charts.save(lab/"segments.png")
    save_json(lab/"segmentation.json",dict(guides=cuts,seams=diagnostics))
    print("Shared ink",[[s for s in line if s["shared"]] for line in diagnostics])


def observed(n):
    row = load_trace(LAB/f"observed-{n}.npz")
    assert "".join(ch for ch,_,_ in row)==TEXT
    return row


def question_geometry(mask):
    """Locate the top-left mark and the wider ink rows in the inner 口."""
    l,t,r,b = bound_mask(mask)
    w,h = r-l,b-t
    ink = shape_mask(mask)[t:b,l:r]
    dot_area = ink[:round(.47*h),:round(.35*w)]
    _,_,stats,_ = cv2.connectedComponentsWithStats(dot_area,8)
    dot = max(stats[1:].tolist(),key=lambda s:s[4])

    # The generated 口 continues into a thin diagonal and the right jamb.
    # Measure its compact body by the same rule for both generated and real ink.
    x0,x1 = round(.24*w), round(.80*w)
    y0,y1 = round(.27*h), round(.83*h)
    center = ink[y0:y1,x0:x1]
    _,labels,stats,_ = cv2.connectedComponentsWithStats(center,8)
    which = 1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    retained = labels == which
    wide_rows = np.flatnonzero(retained.sum(axis=1) >= max(4,int(np.ceil(.16*w))))
    assert len(wide_rows)>=3
    ys,xs = np.where(retained & (np.arange(len(center))[:,None]>=wide_rows.min()) &
                     (np.arange(len(center))[:,None]<=wide_rows.max()))
    left,right = int(xs.min()+x0),int(xs.max()+x0+1)
    top,bottom = int(ys.min()+y0),int(ys.max()+y0+1)
    return dict(width=w,height=h,dot_height=dot[3],dot_box=[l+dot[0],t+dot[1],l+dot[0]+dot[2],t+dot[1]+dot[3]],
                inner_width=right-left,inner_height=bottom-top,
                inner_x=(left+right)/(2*w),inner_y=(top+bottom)/(2*h),
                inner_box=[l+left,t+top,l+right,t+bottom])


def measure(row,base):
    m = layout(row,base)
    m["question"] = question_geometry(row[QUESTION][1])
    m["ending_width"] = m["boxes"][-2][2] - m["boxes"][ENDING][0]
    return m


def score(pred,lines):
    p = measure(pred,PITCH)
    errors = defaultdict(list)
    for n in lines:
        row = observed(n)
        m = measure(row,base_for(n))
        for key in ("width","ending_width"):
            errors[key].append(abs(p[key]-m[key]))
        for key in ("width","height","dot_height","inner_width","inner_height","inner_x","inner_y"):
            # Even at the join on line four the upper dot and inner 口 are isolated.
            if key in ("width","height") and not clear(n,QUESTION):
                continue
            errors["question_"+key].append(abs(p["question"][key]-m["question"][key]))
        for i,ch in enumerate(TEXT):
            if not clear(n,i):
                continue
            if ch != "。":
                diff = outline_pair(pred[i][1],row[i][1])
                errors["outline"].append(diff)
                if i == QUESTION:errors["question_outline"].append(diff)
            if i+1<len(TEXT) and clear(n,i+1):
                for key in ("centers","gaps"):
                    diff = abs(p[key][i]-m[key][i])
                    errors[key].append(diff)
                    if ENDING<=i<len(TEXT)-2:errors["ending_"+key].append(diff)
    return dict(lines=list(lines),prediction=p,mean={k:float(np.mean(v)) for k,v in errors.items()},
                counts={k:len(v) for k,v in errors.items()})


def blind():
    meta,pred = sealed()
    reg = read(LAB/"registration.json")
    assert reg["photo"]==sha(RAW) and reg["blank_core"]<6
    assert reg["alignment"]["holdout_p90"]<3.5
    actual = [measure(observed(n),base_for(n)) for n in range(1,6)]
    assert all(5<=r["widths"][-1]<=15 and 3<=r["heights"][-1]<=17 for r in actual)
    same = [outline_pair(observed(n)[QUESTION][1],observed(k)[QUESTION][1])
            for n,k in combinations((3,4,5),2) if clear(n,QUESTION) and clear(k,QUESTION)]
    record = dict(text=TEXT,photo=sha(RAW),frozen=meta["sha256"],inputs=len(read(FREEZE/"inputs.json")),
                  page_lines=[6,7,8,9,10],terminal_period=[True]*5,
                  traces=[sha(LAB/f"observed-{n}.npz") for n in range(1,6)],
                  excluded={str(k):[list(pair) for pair in v] for k,v in CONTACT.items()},
                  registration=sha(LAB/"registration.json"),actual=actual,
                  all_five=score(pred,range(1,6)),held=score(pred,(3,4,5)),
                  human_question_outline=float(np.mean(same)),human_pairs=len(same))
    save_json(LAB/"blind.json",record,keep=True)
    return record


if __name__ == "__main__":
    cv2.setNumThreads(2)
    prepare()
    extract()
    blind()
