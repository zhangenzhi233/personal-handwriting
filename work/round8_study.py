"""Measure the five repetitions of the star sentence in ruled-paper coordinates."""
import json
from itertools import combinations

import cv2
import numpy as np
from PIL import Image, ImageDraw
from numpy.lib.stride_tricks import sliding_window_view

from experiment import bound_mask, outline_pair
from ink_samples import OLD, ROOT, image_for
from operator_study import save_json
from review_pages import N, PITCH, W, detect, handwriting
from round2_extract import curved_seam
from round2_figures import font
from round2_freeze import dump_trace, sha
from round3_score import ink_box, load_trace
from round7_result import NEXT as PROMPT, NEXT_DIR as SEAL, preserve_prediction

LAB = ROOT / "round8"
RAW = OLD / "round8-writing.jpg"
OBSERVED = "我和朋友坐在窗边，抬头看星星"
PAD = 36
# Approximate blank spaces, in the rectified image including its left margin.
# The cut itself follows the palest path between handwritten neighbors.
CUTS = (
    (76,105,138,162,193,227,263,301,314,352,381,408,439),
    (76,108,143,172,208,238,280,310,327,369,401,432,470),
    (73,109,144,169,204,242,282,319,333,372,404,440,478),
    (71,104,142,169,205,246,285,321,335,376,412,443,481),
    (69,103,137,166,201,240,275,313,330,377,411,443,484),
)
# Boundaries that cross one continuous stroke in the original photograph.
TOUCHING = {2: ((6,7),), 5: ((2,3),(10,11))}


def clear(index, line):
    return all(index not in pair for pair in TOUCHING.get(line, ()))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sealed():
    m = read(SEAL / "prediction.json")
    preserve_prediction(m)
    row = load_trace(SEAL / "glyphs.npz")
    assert "".join(x[0] for x in row) == m["text"] == PROMPT == OBSERVED + "。"
    assert sha(SEAL / "glyphs.npz") == m["trace_sha256"]
    assert sha(OLD / "review-blank.jpg") == m["blank_sha256"]
    return m, row


def extract_ink(flat):
    alpha = handwriting(flat)
    # In this warm, compressed photo a blue rule can look gray near a letter.
    # Estimate the underlying rule by its total blue-channel absorption across
    # nine rows. Small vertical registration errors leave that integral stable.
    blue = flat[:, :, 2].astype(np.float32)
    bg = cv2.GaussianBlur(cv2.morphologyEx(blue, cv2.MORPH_CLOSE,
                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33,33))), (0,0), 4)
    absorption = np.clip(1-blue/np.maximum(1,bg), 0, 1)
    for y in range(PITCH, len(alpha)-5, PITCH):
        mass = absorption[y-4:y+5].sum(axis=0)
        window = sliding_window_view(np.pad(mass,(65,65),mode="edge"),131)
        blank = np.percentile(window, 14, axis=1)
        # The printed line starts at PAD; sample the reference inside that tip.
        blank[:PAD+65] = blank[PAD+65]
        evidence = np.clip((mass-blank-.28)/.55,0,1).astype(np.float32)
        alpha[y-2:y+3] *= evidence[None,:]
    return alpha


def prepare():
    LAB.mkdir(exist_ok=True)
    photo = Image.open(RAW).convert("RGB")
    assert photo.size == (1280, 1706)
    # The lower left ends are outside the photograph. Use the visible left ends
    # for extrapolation and the actual right tips of each printed rule.
    endpoints = ((28, 251, 1121, 277), (-16, 1622, 1112, 1598))
    geom = detect(photo, "round8", endpoints)
    lum = np.asarray(photo, dtype=np.float32).mean(axis=2)
    x = np.arange(1150)
    tips = []
    for j, rule in enumerate(geom["rules"]):
        l, r = [float(np.interp(j/N, [0, 1], geom[q])) for q in ("left", "right")]
        knots = l + np.asarray(geom["x"]) * (r-l)
        y = np.rint(np.interp(x, knots, rule)).astype(int)
        trough = lum[y[None, :] + np.arange(-3, 4)[:, None], x].min(axis=0)
        contrast = (lum[y-7, x] + lum[y+7, x]) / 2 - trough
        is_line = np.convolve((contrast > 13).astype(float), np.ones(5), "same") >= 4
        tips.append([int(x[is_line][0]), int(x[(x > 1030) & is_line][-1])])
    edges = np.asarray(tips, dtype=float)
    visible = edges[:, 0] > 1
    edge_fit = np.polyfit(np.flatnonzero(visible), edges[visible, 0], 1)
    edges[~visible, 0] = np.polyval(edge_fit, np.flatnonzero(~visible))
    flat,mx=flatten_rules(photo,geom,edges,7)
    alpha = extract_ink(flat)
    alpha[mx < 1] = 0
    image = Image.fromarray(flat)
    image.crop((0, 17, 579, 5*PITCH+10)).save(LAB/"registered-photo.png")
    np.savez_compressed(LAB/"registered.npz", alpha=alpha)
    save_json(LAB/"geometry.json", dict(raw_sha256=sha(RAW), measured_tips=tips,
              interpolated_tips=edges.tolist(), left_fit=edge_fit.tolist(), geometry=geom,
              padding=PAD, blank_core_pixels=int(np.count_nonzero(alpha[5*PITCH+12:6*PITCH+10, PAD:550]>.26))))
    scale=1.5
    guide=Image.new("RGB",(840,5*115),"white")
    d=ImageDraw.Draw(guide)
    for n in range(5):
        top=18+n*PITCH
        im=image_for(alpha[top:top+55,:555],1.08)
        guide.paste(im.resize((round(im.width*scale),round(im.height*scale))), (0,n*115+18))
        for col in range(0,555,20):
            if col % 40 == 0:
                d.text((col*scale,n*115),str(col),font=font(13),fill="#864735")
            d.line((col*scale,n*115+14,col*scale,n*115+20),fill="#a76c58")
    guide.save(LAB/"coordinate-guide.png")


def flatten_rules(photo,geom,edges,intervals):
    """Map each photographed rule to a 64-pixel pitch, retaining the left margin."""
    yy,xx=np.mgrid[0:intervals*PITCH+1,-PAD:W+1]
    v=yy[:,0]/PITCH
    xl,xr=[np.interp(v,np.arange(N+1),e)[:,None] for e in edges.T]
    mx=xl+xx/W*(xr-xl)
    rows_y=[]
    for j,rule in enumerate(geom["rules"][:intervals+1]):
        l,r=[float(np.interp(j/N,[0,1],geom[q])) for q in ("left","right")]
        knots=l+np.asarray(geom["x"])*(r-l)
        dest_x=edges[j,0]+xx[0]/W*(edges[j,1]-edges[j,0])
        line=np.interp(dest_x,knots,rule)
        margin=dest_x<knots[0]
        slope=(rule[3]-rule[0])/(knots[3]-knots[0])
        line[margin]+=(dest_x[margin]-knots[0])*slope
        rows_y.append(line)
    lo=np.minimum(v.astype(int),intervals-1)
    frac=(v-lo)[:,None]
    my=np.asarray(rows_y)[lo]*(1-frac)+np.asarray(rows_y)[lo+1]*frac
    flat=cv2.remap(np.asarray(photo),mx.astype("f"),my.astype("f"),cv2.INTER_CUBIC,
                   borderMode=cv2.BORDER_REPLICATE)
    return flat,mx


def trim_cell(part):
    """Preserve soft ink edges around connected components with a dark core."""
    count,labels,stats,_=cv2.connectedComponentsWithStats((part>.11).astype("B"),8)
    ids=[k for k in range(1,count) if stats[k,cv2.CC_STAT_AREA]>=3 and part[labels==k].max()>.31]
    keep=cv2.dilate(np.isin(labels,ids).astype("B"),np.ones((3,3),"B"))
    part=np.where(keep,part,0)
    yy,xx=np.where(part>.105)
    x0=max(0,int(xx.min())-1);x1=min(part.shape[1],int(xx.max())+2)
    y0=max(0,int(yy.min())-1);y1=min(part.shape[0],int(yy.max())+2)
    return part[y0:y1,x0:x1].copy(),(x0,y0,x1,y1)


def trace_rows():
    alpha = np.load(LAB/"registered.npz")["alpha"]
    board=Image.new("RGB",(840,5*84),"#f6f7f4")
    d=ImageDraw.Draw(board)
    rows=[]; cut_quality=[]; ends=[]
    for j,guides in enumerate(CUTS):
        base=(j+1)*PITCH
        top=base-48
        strip=alpha[top:base+12,:570]
        h,w=strip.shape
        seams=[np.full(h,22), *[curved_seam(strip.T,np.full(h,pos),6) for pos in guides], np.full(h,550)]
        diag=[]
        for i,s in enumerate(seams[1:-1]):
            rr=np.arange(h)
            # Both sides must carry ink for this seam to actually split a stroke.
            shared=np.minimum(strip[rr,s-1],strip[rr,s])
            diag.append([int((shared>.28).sum()),round(float(shared.max()),3)])
        cut_quality.append(diag)
        row=[]
        for i,ch in enumerate(OBSERVED):
            l,r=seams[i:i+2]
            start,stop=int(l.min()),int(r.max())
            cols=np.arange(start,stop)[None,:]
            part=strip[:,start:stop]*((cols>=l[:,None])&(cols<r[:,None]))
            if j==2 and i==0:
                # A short piece of printed rule is attached to the left of 我.
                part[(np.abs(np.arange(h)-(base-top))<=2)[:,None] & (cols<40)] = 0
            # A weak isolated residual from the printed rule can occur more
            # than a character-width away. Only retain components with ink cores.
            mask,(x0,y0,x1,y1)=trim_cell(part)
            box=[start+x0-PAD,top+y0,start+x1-PAD,top+y1]
            row.append((ch,mask,box))
            thumb=image_for(mask,1.12)
            if thumb.width>56:thumb.thumbnail((56,55))
            bx=i*60+(60-thumb.width)//2
            board.paste(thumb,(bx,j*84+3))
            d.text((i*60+28,j*84+61),ch,font=font(15),anchor="mm",fill="#28463e")
        # Reserve 55 further pixels to check for a mark after the final star.
        right=ink_box(row[-1])[2]+PAD
        tail=strip[:,right+2:right+57]
        ends.append(dict(right=int(right-PAD),following_core_pixels=int((tail>.32).sum())))
        rows.append(row)
        dump_trace(LAB/f"observed-{j+1}.npz",row)
    board.save(LAB/"segments-review.png")
    save_json(LAB/"segmentation.json", dict(guides=CUTS,seams=cut_quality,end_checks=ends))
    return rows


def layout(row, base):
    boxes = [ink_box(e) for e in row]
    a = np.asarray(boxes)
    return dict(boxes=boxes, widths=(a[:,2]-a[:,0]).tolist(), heights=(a[:,3]-a[:,1]).tolist(),
                bottoms=(a[:,3]-base).tolist(), gaps=(a[1:,0]-a[:-1,2]).tolist(),
                centers=np.diff((a[:,0]+a[:,2])/2).tolist(),
                width=int(a[:,2].max()-a[:,0].min()))


def score(pred, rows, lines):
    prefix=pred[:len(OBSERVED)]
    assert "".join(t[0] for t in prefix)==OBSERVED
    predicted=layout(prefix,PITCH)
    measures={key:[] for key in ("center","outline","bottom","width","edge","span")}
    stars=[];comma=[]
    for n in lines:
        row=rows[n-1]
        actual=layout(row,n*PITCH)
        measures["span"].append(abs(predicted["width"]-actual["width"]))
        for i,c in enumerate(OBSERVED):
            if not clear(i,n):
                continue
            if c!="，":
                measures["outline"].append(outline_pair(prefix[i][1],row[i][1]))
                for key,target in (("bottom","bottoms"),("width","widths")):
                    measures[key].append(abs(predicted[target][i]-actual[target][i]))
            if i+1<len(row) and clear(i+1,n):
                measures["center"].append(abs(predicted["centers"][i]-actual["centers"][i]))
                measures["edge"].append(abs(predicted["gaps"][i]-actual["gaps"][i]))
        stars.extend(outline_pair(prefix[i][1],row[i][1]) for i in (12,13))
        comma.append(outline_pair(prefix[8][1],row[8][1]))
    return dict(lines=list(lines), mean={k:float(np.mean(v)) for k,v in measures.items()},
                counts={k:len(v) for k,v in measures.items()},star_outline=float(np.mean(stars)),
                comma_outline=float(np.mean(comma)), prediction=predicted)


def blind():
    meta,pred=sealed()
    rows=[load_trace(LAB/f"observed-{n}.npz") for n in range(1,6)]
    assert all("".join(t[0] for t in r)==OBSERVED for r in rows)
    assert all(q["following_core_pixels"]==0 for q in read(LAB/"segmentation.json")["end_checks"])
    actual=[layout(r,n*PITCH) for n,r in enumerate(rows,1)]
    human_shape=[outline_pair(rows[n-1][i][1],rows[k-1][i][1])
                 for n,k in combinations((3,4,5),2) for i,c in enumerate(OBSERVED)
                 if c!="，" and clear(i,n) and clear(i,k)]
    report=dict(prompt=PROMPT,observed=OBSERVED,terminal_period=[False]*5,raw=sha(RAW),
                predicted_sha256=meta["paper_sha256"], glyphs_sha256=meta["trace_sha256"],
                input_count=len(read(SEAL/"inputs.json")),
                geometry=sha(LAB/"geometry.json"),measured_trace=[sha(LAB/f"observed-{n}.npz") for n in range(1,6)],
                full_prediction=layout(pred,PITCH),actual=actual,all_five=score(pred,rows,range(1,6)),
                held=score(pred,rows,(3,4,5)),touching=TOUCHING,
                human_outline=float(np.mean(human_shape)),human_comparisons=len(human_shape))
    # JSON normalizes numbered dictionary keys and tuples before equality on replay.
    save_json(LAB/"blind.json",json.loads(json.dumps(report)),keep=True)
    return report


if __name__ == "__main__":
    cv2.setNumThreads(2)
    prepare()
    trace_rows()
    blind()
