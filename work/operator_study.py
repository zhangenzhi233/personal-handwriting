"""Measure the photographed operator grid against the masks saved before it was written."""
from itertools import combinations
import json

import cv2
import numpy as np
from PIL import Image

from experiment import bound_mask, shape_mask
from ink_samples import OLD, ROOT, STUDY, attenuation, crop_ink, gray
from paper_render import mask_data, srgb_to_linear
from round2_freeze import dump_trace, sha
from round2_geometry import estimate_rule
from round3_score import ink_box, load_trace
from symbol_prediction import freeze

SIGNS = "+±=≠×÷"
LAB = ROOT / "symbols" / "operators-study"
FROZEN = ROOT / "symbols" / "operators-blind"
PAPER = OLD / "operators-paper.jpg"
WRITTEN = OLD / "operators-writing.jpg"
# Manually read only the cell centers in the untouched 1280 × 1706 photograph.
CENTERS_X = [[162,193,227,257,286], [168,201,232,263,291], [166,201,235,267,296],
             [168,200,235,266,296], [168,198,234,265,297], [169,201,237,267,300]]
CENTERS_Y = [[318,318,318,318,317], [362,360,361,360,360], [406,405,404,403,402],
             [445,443,441,440,439], [483,480,476,475,472], [515,514,510,509,507]]
RULES = {"paper": ((128,274,1174,320), (97,1573,1175,1574)),
         "written": ((145,281,1172,315), (125,1577,1185,1537))}


def save_json(path, obj, keep=False):
    data = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
    if keep and path.exists():
        assert json.loads(path.read_text(encoding="utf8")) == obj, path
    else:
        path.write_text(data, encoding="utf8")


def scene(image, name, endpoints=None):
    if endpoints is None:
        endpoints = RULES[name]
    (xt, top), (xb, bot) = [estimate_rule(image, bound) for bound in endpoints]
    u = np.linspace(0, 1, len(xt))
    grid = np.linspace(0, 1, 1067)
    curve = [np.interp(grid, u, edge) for edge in [top, bot]]
    v = np.arange(1286, dtype=np.float32)[:, None] / 1285
    x = (1-v)*np.interp(grid, u, xt) + v*np.interp(grid, u, xb)
    y = (1-v)*curve[0] + v*curve[1]
    # An independent dense check between the sampled ruler knots, avoiding the faint tips.
    residuals = []
    ygray = gray(image)
    sm = cv2.GaussianBlur(ygray, (7,1), 1.8)
    contrast = cv2.GaussianBlur(sm, (1,0), 4) - sm
    for xs, edge in [(xt,top), (xb,bot)]:
        check = (xs[:-1]+xs[1:])*.5
        for px in check[1:-1]:
            fitted = float(np.interp(px, xs, edge))
            ix, iy = round(px), round(fitted)
            val = contrast[iy-3:iy+4,ix-1:ix+2].mean(axis=1)
            rel = np.arange(-3,4)
            w = np.maximum(0,val-.23*val.max())
            residuals.append(abs(iy+float(np.average(rel,weights=w))-fitted))
    g = dict(w=image.width,h=image.height,left=[float(xt[0]),float(xb[0])],
             right=[float(xt[-1]),float(xb[-1])],x=u.tolist(),top=top.tolist(),bot=bot.tolist(),
             uv_width=1066,uv_height=1285)
    for key, arr in [("top",top),("bottom",bot)]:
        g[key+"_curve_px"] = float(np.max(np.abs(arr-np.linspace(arr[0],arr[-1],len(arr)))))
    g["ruler_hold_p90_px"] = float(np.percentile(residuals,90))
    g["ruler_check_points"] = len(residuals)
    g["blurred_paper_luminance_p5_p50_p95"] = np.percentile(
        cv2.GaussianBlur(ygray,(0,0),18)[565:1470,160:1100],[5,50,95]).round(2).tolist()
    return g, np.dstack([x,y]).astype(np.float32)


def spectra(image):
    rgb = np.array(image.convert("RGB"),np.float32)[299:532,149:213]/255
    bg = cv2.GaussianBlur(cv2.morphologyEx(rgb,cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(23,23))),(0,0),3)
    strong = 1-rgb.mean(axis=2)/bg.mean(axis=2) > .34
    density = -np.log(np.clip(srgb_to_linear(rgb[strong])/srgb_to_linear(bg[strong]),.015,.999))
    return np.median(density/density.mean(axis=1,keepdims=True),axis=0).tolist(), float(np.median(bg[strong]))


def uv(g, x, y):
    v=.1
    for _ in range(4):
        lo,hi = [(1-v)*p[0]+v*p[1] for p in [g["left"],g["right"]]]
        u=(x-lo)/(hi-lo)
        a,b=[np.interp(u,g["x"],g[n]) for n in ("top","bot")]
        v=(y-a)/(b-a)
    return u*g["uv_width"],v*g["uv_height"]


def extract():
    LAB.mkdir(exist_ok=True)
    photo=Image.open(WRITTEN).convert("RGB")
    blank=Image.open(PAPER).convert("RGB")
    assert photo.size == blank.size == (1280,1706)
    source={"paper":sha(PAPER),"writing":sha(WRITTEN)}
    assert list(source.values())==["07509eab2e8242099f841254eec85cefbe5649f3a774fca31de102a6c2c51bae",
                                  "2f785411e5c90d3fc7b33c5104b90f9fcc649fc7d925dc7d15b88e8f50383721"]
    geom,mapping=scene(photo,"written")
    target,_=scene(blank,"paper")
    target["spectrum"],target["ref_paper"]=spectra(photo)
    save_json(LAB/"paper.json",target)
    canonical=Image.fromarray(cv2.remap(np.array(photo),mapping,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE))
    field=attenuation(canonical)
    rows=[]; cells=[]
    for j,ch in enumerate(SIGNS):
        line=[]
        for k in range(5):
            cx,cy=CENTERS_X[j][k],CENTERS_Y[j][k]
            l=(cx+CENTERS_X[j][k-1])/2 if k else cx-15
            r=(cx+CENTERS_X[j][k+1])/2 if k<4 else cx+15
            t=(cy+CENTERS_Y[j-1][k])/2 if j else cy-16
            b=(cy+CENTERS_Y[j+1][k])/2 if j<5 else cy+15
            corners=np.array([uv(geom,x,y) for x in [l,r] for y in [t,b]])
            x0,y0,x1,y1=np.r_[np.floor(corners.min(axis=0)),np.ceil(corners.max(axis=0))].astype(int)
            def white_seam(near):
                return min(range(near-6,near+7),key=lambda y:
                           (np.count_nonzero(field[y-1:y+2,x0:x1]>.095),abs(y-near)))
            area=(x0,white_seam(y0),x1,white_seam(y1))
            a,box=crop_ink(field,area)
            core=ink_box((ch,a,box))
            assert min(core[0]-area[0],core[1]-area[1],area[2]-core[2],area[3]-core[3])>=1,(ch,k,core,area)
            count=cv2.connectedComponents(shape_mask(a))[0]-1
            if ch in "=÷": assert count == {"=":2,"÷":3}[ch],(ch,k,count)
            line.append((ch,a,box))
            cells.append(dict(sign=ch,column=k+1,source_cell=[l,t,r,b],paper_ink_box=ink_box(line[-1]),components=count))
        rows.append(line)
    flattened=[item for line in rows for item in line]
    dump_trace(LAB/"observed.npz",flattened)
    # All sizable ink components in the complete writing region must appear in exactly one cell.
    union=np.zeros_like(field)
    for _,a,(l,t,r,b) in flattened: union[t:b,l:r]=np.maximum(union[t:b,l:r],a)
    window=np.s_[13:265,2:190]
    n,labels,stats,_=cv2.connectedComponentsWithStats(np.uint8(field[window]>.19),8)
    keep=np.flatnonzero((np.arange(n)>0)&(stats[:,cv2.CC_STAT_AREA]>=3))
    uncovered=int(np.count_nonzero(np.isin(labels,keep)&(union[window]<.12)))
    assert uncovered==0,uncovered
    save_json(LAB/"extraction.json",dict(source=source,cells=cells,uncovered_core_pixels=uncovered,
              written_geometry=geom,blank_geometry=target))
    return rows


def geometry(a):
    bw=shape_mask(a)
    l,t,r,b=bound_mask(a)
    info=dict(width=r-l,height=b-t,aspect=(r-l)/(b-t))
    n,_,stats,centers=cv2.connectedComponentsWithStats(bw,8)
    info["parts"]=int(n-1)
    if n==4:
        top,bar,bot=sorted(range(1,n),key=lambda k:centers[k,1])
        info["dot_gaps"]=[int(stats[bar,1]-stats[top,1]-stats[top,3]),int(stats[bot,1]-stats[bar,1]-stats[bar,3])]
        info["dot_sizes"]=[stats[k,2:4].astype(int).tolist() for k in (top,bot)]
    if b-t>=9:
        ys,xs=np.where(bw[t:b,l:r])
        tips=ys<max(2,round((b-t)*.10));feet=ys>=b-t-max(2,round((b-t)*.10))
        info["slant_from_vertical_deg"]=float(np.degrees(np.arctan2(xs[tips].mean()-xs[feet].mean(),
                                                                  ys[feet].mean()-ys[tips].mean())))
    return info


def outline(a):
    l,t,r,b=bound_mask(a)
    binary=shape_mask(a)[t:b,l:r].astype(np.float32)
    factor=72/max(binary.shape)
    h,w=[max(1,round(n*factor)) for n in binary.shape]
    patch=cv2.resize(binary,(w,h),interpolation=cv2.INTER_LINEAR)>.5
    canvas=np.zeros((84,84),np.uint8)
    y,x=(84-h)//2,(84-w)//2
    canvas[y:y+h,x:x+w]=patch
    edge=canvas-cv2.erode(canvas,np.ones((3,3),np.uint8))
    return edge.astype(bool),cv2.distanceTransform(1-edge,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)


def distance(a,b):
    ea,da=a;eb,db=b
    return 100/72*float((da[eb].mean()+db[ea].mean())/2)


def blind(rows):
    freeze()
    manifest=json.loads((FROZEN/"prediction.json").read_text(encoding="utf8"))
    for path,digest in manifest["sources"].items(): assert sha(ROOT/path)==digest,path
    pred=load_trace(FROZEN/"glyphs.npz")
    assert "".join(c for c,_,_ in pred)==SIGNS
    results={}
    for (ch,p,_),row in zip(pred,rows):
        obs=[outline(a) for _,a,_ in row];fixed=outline(p)
        boxes=[ink_box(e) for e in row]
        results[ch]=dict(predicted=geometry(p),observed=[geometry(a) for _,a,_ in row],
                         outline=[distance(fixed,o) for o in obs],
                         between_writings=[distance(a,b) for a,b in combinations(obs,2)],
                         center_pitch=[(r[0]+r[2]-l[0]-l[2])/2 for l,r in zip(boxes,boxes[1:])],
                         edge_gaps=[r[0]-l[2] for l,r in zip(boxes,boxes[1:])])
    report=dict(prediction_sha256=sha(FROZEN/"prediction.json"),photo_sha256=sha(WRITTEN),
                metric="symmetric contour distance as a percentage of the longer side after thresholding, centering and aspect-preserving resizing",
                signs=results,layout="Six homogeneous rows. Adjacent different signs and sign–digit spacing are unobserved in this photograph.")
    save_json(LAB/"blind.json",report,keep=True)
    return report


if __name__=="__main__":
    rows=extract()
    result=blind(rows)
    for ch,s in result["signs"].items():
        print(ch,s["predicted"],[round(x["aspect"],2) for x in s["observed"]],
              "gaps",s["edge_gaps"],"error",round(np.mean(s["outline"]),2))
    print("blank geometry",json.loads((LAB/"paper.json").read_text(encoding="utf8"))["ruler_hold_p90_px"])
