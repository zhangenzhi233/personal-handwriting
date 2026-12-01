"""Measure the five photographed set identities against their saved pre-photo prediction."""
import json
from shutil import copyfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from division_measure import assign_glyphs, paper_coordinates
from division_result import SET_LAB, SET_TEXT, freeze_set
from experiment import shape_mask
from expression_measure import save_score
from ink_samples import FILES, OLD, ROOT, attenuation, clean, image_for
from operator_study import distance, outline, save_json
from round2_figures import font
from round2_freeze import dump_trace, sha
from round3_score import ink_box, load_trace

LAB=ROOT/"symbols"/"set-expression-study"
SOURCE = FILES / "set-expression-writing.jpg"
PHOTO=OLD/"set-expression-writing.jpg"
PHOTO_SHA="35accf67801865eccb613b1d3e52fa762925ee542a75b161c0c2efc5c5c4491f"
NEW_RULES=((126,263,1181,326),(95,1615,1185,1575))
OLD_FEATURES_IN_NEW=[(122,128,575,261),(124,286,312,526),(349,292,548,520),
                     (581,294,854,516),(89,1617,510,1659),(866,1578,1222,1622)]
ROW_HEIGHTS=[(555,550),(602,586),(648,629),(693,666),(737,705)]
CENTERS=[
    [142,168,187,201,226,251,271,290,311],
    [134,164,186,202,226,249,265,291,315],
    [132,166,187,206,229,253,267,296,320],
    [131,162,183,202,228,256,268,299,325],
    [131,161,183,205,232,262,276,305,329],
]


def check_prediction():
    record=freeze_set()
    for name,digest in record["inputs"].items():
        assert any(p.is_file() and sha(p)==digest for p in (ROOT/name,SET_LAB/"source"/name)),name
    return record


def sheet_ink():
    LAB.mkdir(exist_ok=True)
    if not PHOTO.is_file():copyfile(SOURCE,PHOTO)
    assert sha(SOURCE)==sha(PHOTO)==PHOTO_SHA
    old=Image.open(OLD/"expressions-writing.jpg").convert("RGB")
    photo=Image.open(PHOTO).convert("RGB")
    mapping,registration=paper_coordinates(old,photo,current=OLD_FEATURES_IN_NEW,
        near_box=(132,420,313,528),new_rules=NEW_RULES,check_x=(138,340),adjust_to_rulers=False)
    # A few leftmost strokes extend beyond the printed rule's end in this camera view.
    pad=40
    tangent=(mapping[:,5,:]-mapping[:,0,:])/5
    mapping=np.concatenate((mapping[:,:1]+np.arange(-pad,0,dtype=np.float32)[None,:,None]*tangent[:,None],mapping),axis=1)
    flat=Image.fromarray(cv2.remap(np.asarray(photo),mapping,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE))
    mx,my=mapping[:,:,0],mapping[:,:,1]
    area=(mx>108)&(mx<352)&(my>528)&(my<757)
    py,px=np.where(area); left,top=px.min(),py.min()
    window=np.s_[top:py.max()+1,left:px.max()+1]
    x,y=mx[window],my[window]; ink=np.where(area[window],attenuation(flat)[window],0)
    frac=np.clip((x-134)/(325-134),0,1)
    centers=[(1-frac)*l+frac*r for l,r in ROW_HEIGHTS]
    bounds=[np.full_like(x,528)]+[(a+b)/2 for a,b in zip(centers,centers[1:])]+[np.full_like(x,757)]
    return ink,x,y,bounds,int(left-pad),int(top),registration


def split_sheet(field,centers,text,lab,source_sha,title,split_line=None,*,wide_tokens=()):
    ink,x,y,bounds,left,top,registration=field
    all_ink=np.zeros_like(ink);rows=[];cells=[]
    cell_width=147 if wide_tokens else 95
    row_height=111 if wide_tokens else 83
    qa=Image.new("RGB",(48+cell_width*len(text),87+row_height*len(centers)),"white");draw=ImageDraw.Draw(qa)
    draw.text((19,9),title,font=font(23),fill="#254b39")
    for j,anchors in enumerate(centers):
        selected=(y>=bounds[j])&(y<bounds[j+1])
        if split_line is None:
            line,owner=assign_glyphs(ink,selected,x,np.asarray(anchors),thresholds=(.32,.38,.45,.50,.56,.60,.64))
        else:
            line,owner=split_line(ink,selected,x,y,j,np.asarray(anchors))
        row=[]
        for i,c in enumerate(text):
            part=np.where(owner==i+1,line,0)
            yy,xx=np.where(part>.018)
            l=max(0,xx.min()-1);r=min(part.shape[1],xx.max()+2)
            t=max(0,yy.min()-1);b=min(part.shape[0],yy.max()+2)
            a=part[t:b,l:r]
            box=[int(k) for k in (left+l,top+t,left+r,top+b)]
            token=(c,a,box);dark=ink_box(token)
            assert 5<=dark[2]-dark[0]<=(76 if c in wide_tokens else 36) and 6<=dark[3]-dark[1]<=45,(j,i,c,dark)
            parts=cv2.connectedComponents(shape_mask(a))[0]-1
            if c=="=":assert parts==2,(j,i,c,parts)
            assert not np.any((part>.12)&(all_ink>.12))
            np.maximum(all_ink,part,out=all_ink)
            row.append(token)
            cells.append(dict(row=j+1,column=i+1,token=c,box=dark,components=parts))
            thumb=image_for(a).resize((2*a.shape[1],2*a.shape[0]),Image.Resampling.LANCZOS)
            xx=29+cell_width//2+cell_width*i;yy=94+row_height*j
            qa.paste(thumb,(xx-thumb.width//2,yy-thumb.height//2))
            draw.text((xx,yy+(47 if wide_tokens else 37)),c,font=font(14),fill="#516f60",anchor="mm")
        draw.text((14,85+row_height*j),str(j+1),font=font(18),fill="#335348")
        rows.append(row)
    missing=int(np.count_nonzero((clean(ink)>.20)&(all_ink<.12)))
    assert missing==0,missing
    qa.save(lab/"segments.png")
    dump_trace(lab/"observed.npz",[v for row in rows for v in row])
    save_json(lab/"source.json",dict(photo_sha256=source_sha,registration=registration,
        cells=cells,uncovered_core_pixels=missing))
    return rows,registration


def extract():
    return split_sheet(sheet_ink(),CENTERS,SET_TEXT,LAB,PHOTO_SHA,"集合式的 45 个字样")


def observed_rows(lab=LAB,text=SET_TEXT):
    data=load_trace(lab/"observed.npz"); n=len(text)
    rows=[data[i:i+n] for i in range(0,len(data),n)]
    assert len(rows)==5 and all([c for c,_,_ in row]==list(text) for row in rows)
    return rows


def layout(row,relative=.42):
    boxes=[]
    for tok,a,(x,y,_,_) in row:
        ys,xs=np.where(a>max(.085,relative*np.percentile(a[a>.08],85)))
        boxes.append((int(x+xs.min()),int(y+ys.min()),int(x+xs.max()+1),int(y+ys.max()+1)))
    b=np.asarray(boxes); centers=(b[:,:2]+b[:,2:])/2;cx,cy=centers.T
    heights=b[:,3]-b[:,1];letters=[i for i,(c,_,_) in enumerate(row) if c.isascii() and c.isalpha()]
    signs={}
    for i,(c,_,_) in enumerate(row):
        if c not in "∪∩":continue
        adjacent=[max(j for j in letters if j<i),min(j for j in letters if j>i)]
        def at(values):return float(np.interp(cx[i],cx[adjacent],values[adjacent]))
        signs[c]=dict(height=int(heights[i]),letter_height=at(heights),
            height_ratio=float(heights[i]/at(heights)),center_lift=at(cy)-cy[i],
            bottom_lift=at(b[:,3])-float(b[i,3]),left=int(b[i,0]-b[i-1,2]),right=int(b[i+1,0]-b[i,2]))
    return dict(width=int(b[:,2].max()-b[:,0].min()),boxes=b.tolist(),heights=heights.tolist(),
                gaps=(b[1:,0]-b[:-1,2]).tolist(),signs=signs)


def score(pred,actual):
    base=layout(pred);real=[layout(r) for r in actual]
    def mae(k):return float(np.mean([np.abs(np.asarray(base[k])-a[k]) for a in real]))
    def sign_error(k):return float(np.mean([abs(base["signs"][c][k]-a["signs"][c][k]) for a in real for c in "∪∩"]))
    target=[outline(a) for _,a,_ in pred]
    shapes=[[outline(a) for _,a,_ in r] for r in actual]
    diffs=np.asarray([[distance(t,h) for t,h in zip(target,r)] for r in shapes])
    human=np.mean([[distance(u,v) for u,v in zip(x,y)] for n,x in enumerate(shapes) for y in shapes[n+1:]])
    sign_indices=[i for i,(c,_,_) in enumerate(pred) if c in ("∪","∩")]
    errors=dict(gap=mae("gaps"),height=mae("heights"),width=mae("width"),sign_height=sign_error("height"),
                sign_axis=sign_error("center_lift"),sign_gap=(sign_error("left")+sign_error("right"))/2,
                contour=float(diffs.mean()),sign_contour=float(diffs[:,sign_indices].mean()),human_contour=float(human))
    return dict(pred=base,real=real,errors=errors,contour_by_position=diffs.tolist())


def main():
    cv2.setNumThreads(2);fixed=check_prediction();rows,reg=extract()
    result=score(load_trace(SET_LAB/"glyphs.npz"),rows)
    result.update(frozen_sha256=fixed["full"],photo_sha256=PHOTO_SHA,observed_sha256=sha(LAB/"observed.npz"),
                  edge_checks={str(t):[layout(row,t)["signs"] for row in rows] for t in (.34,.50)})
    save_score(LAB/"blind.json",result)
    print("registration",reg["nearby"],"widths",result["pred"]["width"],[r["width"] for r in result["real"]])
    for c in "∪∩":
        for k in ("height","height_ratio","center_lift","left","right"):
            print(c,k,round(result["pred"]["signs"][c][k],2),[round(r["signs"][c][k],2) for r in result["real"]])


if __name__=="__main__":main()
