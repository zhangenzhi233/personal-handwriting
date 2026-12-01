"""Compare the rightmost handwritten repetitions to their sealed division-expression prediction."""
import json
from shutil import copyfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from expression_measure import layout, metrics, save_score
from expression_result import TRANSFER, TRANSFER_SEED, TRANSFER_TEXT, next_prediction
from experiment import shape_mask
from ink_samples import FILES, OLD, ROOT, attenuation, clean, image_for
from operator_study import scene, save_json
from round2_figures import font
from round2_freeze import dump_trace, sha
from round3_register import features
from round3_score import ink_box, load_trace

LAB=ROOT/"symbols"/"division-expression-study"
SOURCE = FILES / "division-expression-writing.jpg"
NEW=OLD/"division-expression-writing.jpg"
SHA="439218a759e9d3ce72ce624db66236fca24fd9f08b99cc3d2a23afa9c7eda78a"
TEXT=TRANSFER_TEXT
OLD_RULES=((125,271,1194,289),(124,1592,1208,1558))
NEW_RULES=((68,258,1144,270),(85,1621,1202,1546))
ROW_ENDS=[(302,302),(352,344),(384,377),(415,409),(446,440)]
CENTERS=[
    [888,907,925,941,955,969,981,1005,1033,1053,1074],
    [893,914,933,945,957,974,987,1005,1028,1050,1066],
    [890,911,932,949,964,978,990,1011,1030,1050,1070],
    [889,911,930,949,960,977,989,1010,1029,1051,1071],
    [887,909,926,943,956,970,984,1010,1028,1052,1074],
]


def register(old,new,current=None,near_box=(750,290,float("inf"),505)):
    previous=[(109,135,580,256),(126,292,315,526),(351,289,542,525),
              (579,288,852,518),(120,1586,542,1635),(897,1558,1212,1602)]
    if current is None:
        current=[(73,119,522,249),(67,277,249,523),(305,277,500,518),
                 (532,275,812,495),(86,1613,456,1664),(874,1547,1206,1609)]
    f,d=features(old,previous);g,e=features(new,current)
    def neighbours(x,y):
        return {a.queryIdx:a.trainIdx for a,b in cv2.BFMatcher().knnMatch(x,y,k=2) if a.distance<.65*b.distance}
    forward=neighbours(d,e);reverse=neighbours(e,d)
    corr=np.array([(f[i].pt,g[j].pt) for i,j in forward.items() if reverse.get(j)==i])
    _,idx=np.unique(np.round(corr[:,0]),axis=0,return_index=True)
    a,b=corr[idx,0].astype(np.float32),corr[idx,1].astype(np.float32)
    px,py=a.T
    l,t,r,bottom=near_box
    near=(px>l)&(px<r)&(py>t)&(py<bottom)
    held=near|((np.floor(px/79)+np.floor(py/63))%5==2)
    cv2.setRNGSeed(1106)
    h,ok=cv2.findHomography(a[~held],b[~held],cv2.RANSAC,2.8,maxIters=18000,confidence=.999)
    assert h is not None and ok.sum()>130 and near.sum()>15
    err=np.linalg.norm(cv2.perspectiveTransform(a[None],h)[0]-b,axis=1)
    def report(sel):
        return dict(count=int(sel.sum()),median_px=float(np.median(err[sel])),p90_px=float(np.percentile(err[sel],90)))
    return h,dict(fit=int(ok.sum()),held=report(held),nearby=report(near),transform=h.tolist()),(a,b,held,near)


def paper_coordinates(old,new,*,current=None,near_box=(750,290,float("inf"),505),
                      new_rules=NEW_RULES,check_x=(878,1080),adjust_to_rulers=True):
    h,info,checks=register(old,new,current,near_box)
    # Start from the previous sheet's flat coordinates, then project into this new camera view.
    _,m=scene(old,"previous",OLD_RULES)
    mapped=cv2.perspectiveTransform(m.reshape(1,-1,2),h).reshape(m.shape)
    # Compare the independent printed rulers near the new text as a check on extrapolation.
    direct,_=scene(new,"current",new_rules)
    xs=np.linspace(*check_x,21)
    new_y=np.interp(xs,np.linspace(direct["left"][0],direct["right"][0],len(direct["top"])),direct["top"])
    projected_y=np.interp(xs,mapped[0,:,0],mapped[0,:,1])
    info["near_header_difference_px"]=float(np.median(np.abs(projected_y-new_y)))
    # The top of the page bends differently towards the right in this photo.
    # Use the actual two printed curves as vertical anchors for the projective map.
    def corrected_y(x,y):
        target=[]; source=[]
        for i,row,key in [(0,0,"top"),(1,-1,"bot")]:
            target.append(np.interp(x,np.linspace(direct["left"][i],direct["right"][i],len(direct[key])),direct[key]))
            source.append(np.interp(x,mapped[row,:,0],mapped[row,:,1]))
        v=np.clip((y-source[0])/(source[1]-source[0]),0,1)
        return y+(1-v)*(target[0]-source[0])+v*(target[1]-source[1])
    a,b,held,near=checks
    pts=cv2.perspectiveTransform(a[None],h)[0]
    pts[:,1]=corrected_y(pts[:,0],pts[:,1])
    errs=np.linalg.norm(pts-b,axis=1)
    info["corrected_p90_px"]={"held":float(np.percentile(errs[held],90)),"nearby":float(np.percentile(errs[near],90))}
    info["printed_rule_check_p90_px"]=direct["ruler_hold_p90_px"]
    local_error=info["corrected_p90_px"]["nearby"] if adjust_to_rulers else info["nearby"]["p90_px"]
    assert local_error<3 and info["printed_rule_check_p90_px"]<1,info
    info["adjusted_to_current_rulers"]=adjust_to_rulers
    if adjust_to_rulers:mapped[:,:,1]=corrected_y(mapped[:,:,0],mapped[:,:,1])
    return mapped,info


def check_frozen():
    rec=next_prediction()
    for name,digest in rec["inputs"].items():
        assert any(p.is_file() and sha(p)==digest for p in (ROOT/name,TRANSFER/"source"/name)),name
    return rec


def assign_glyphs(ink,selected,photo_x,centers,thresholds=(.32,)):
    # The cores of the close 2+ and (2 pairs separate at this density.
    # Assign their faint edges to the nearest core without dropping any original ink.
    line=clean(np.where(selected,ink,0))
    for threshold in thresholds:
        count,labels,stats,_=cv2.connectedComponentsWithStats(np.uint8(line>threshold),8)
        token_ids=np.zeros(count,np.int16)
        for index in range(1,count):
            region=labels==index
            token_ids[index]=1+np.argmin(np.abs(centers-np.median(photo_x[region])))
        if set(token_ids[1:][stats[1:,cv2.CC_STAT_AREA]>=3])==set(range(1,len(centers)+1)):break
    core=token_ids[labels]
    assert set(np.unique(core))==set(range(len(centers)+1))
    _,near=cv2.distanceTransformWithLabels(np.uint8(core==0),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    nearest_owner=np.zeros(near.max()+1,np.int16)
    nearest_owner[near[core>0]]=core[core>0]
    return line,nearest_owner[near]


def extract():
    LAB.mkdir(exist_ok=True)
    if not NEW.is_file():copyfile(SOURCE,NEW)
    assert sha(NEW)==SHA and sha(SOURCE)==SHA
    old=Image.open(OLD/"expressions-writing.jpg").convert("RGB");new=Image.open(NEW).convert("RGB")
    m,info=paper_coordinates(old,new)
    canon=Image.fromarray(cv2.remap(np.array(new),m,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE))
    mx,my=m[:,:,0],m[:,:,1]
    rect=(mx>871)&(mx<1090)&(my>279)&(my<461)
    cy,cx=np.where(rect);x0,x1=cx.min(),cx.max()+1;y0,y1=cy.min(),cy.max()+1
    region=np.s_[y0:y1,x0:x1]; xx,yy=mx[region],my[region]
    a=np.where(rect[region],attenuation(canon)[region],0)
    # A detached speck beyond the final 2 in the first line is also visible in the photograph.
    speck=(xx>1082)&(yy>290)&(yy<298)
    speck_pixels=int(np.count_nonzero(a[speck]>.20))
    a[speck]=0
    frac=np.clip((xx-882)/(1082-882),0,1)
    ys=[(1-frac)*l+frac*r for l,r in ROW_ENDS]
    bounds=[np.full_like(frac,279)]+[(u+v)/2 for u,v in zip(ys,ys[1:])]+[np.full_like(frac,461)]
    union=np.zeros_like(a);rows=[];inventory=[]
    board=Image.new("RGB",(1050,497),"white");dr=ImageDraw.Draw(board)
    dr.text((24,10),"五遍算式的逐字核对",font=font(25),fill="#234d3b")
    for j,centers in enumerate(CENTERS):
        line,owner=assign_glyphs(a,(yy>=bounds[j])&(yy<bounds[j+1]),xx,np.array(centers));row=[]
        for i,tok in enumerate(TEXT):
            part=line*(owner==i+1);py,px=np.where(part>.018)
            assert len(px)>3,(j,i,tok)
            l=max(0,px.min()-1);r=min(px.max()+2,part.shape[1])
            t=max(0,py.min()-1);b=min(py.max()+2,part.shape[0])
            mask=part[t:b,l:r];box=[int(v) for v in [x0+l,y0+t,x0+r,y0+b]]
            token=(tok,mask,box); ib=ink_box(token)
            assert 4<=ib[2]-ib[0]<=29 and 5<=ib[3]-ib[1]<=39,(j,i,tok,ib)
            n,_,stats,_=cv2.connectedComponentsWithStats(shape_mask(mask),8)
            if tok=="=":assert n-1==2,(j,i,stats)
            if tok=="÷":assert 2<=n-1<=3,(j,i,stats)
            assert not np.any((part>.12)&(union>.12))
            np.maximum(union,part,out=union)
            inventory.append(dict(row=j+1,position=i+1,token=tok,ink_box=ib,parts=stats[1:,cv2.CC_STAT_AREA].tolist()))
            row.append(token)
            thumb=image_for(mask).resize((2*mask.shape[1],2*mask.shape[0]),Image.Resampling.BICUBIC)
            x=97+i*88;y=93+j*84
            board.paste(thumb,(x-thumb.width//2,y-thumb.height//2))
            dr.text((x,y+39),tok,font=font(13),fill="#537866",anchor="mm")
        rows.append(row);dr.text((17,84+j*84),str(j+1),font=font(18),fill="#395548")
    core=clean(a)
    missed=int(np.count_nonzero((core>.20)&(union<.12)))
    assert missed==0,missed
    board.save(LAB/"segments.png")
    dump_trace(LAB/"observed.npz",[token for row in rows for token in row])
    save_json(LAB/"source.json",dict(photo_sha256=SHA,registration=info,glyphs=inventory,uncovered_core_pixels=missed,
                                   excluded_paper_speck=dict(row=1,beyond_last_glyph=True,strong_pixels=speck_pixels)))
    print("geometry",info,"count",len(inventory))
    return rows


def rows_from_file():
    items=load_trace(LAB/"observed.npz"); n=len(TEXT)
    rows=[items[i:i+n] for i in range(0,len(items),n)]
    assert len(rows)==5 and all("".join(v[0] for v in row)==TEXT for row in rows)
    return rows


def threshold_gaps(row,relative):
    boxes=[]
    for _,a,(x,y,r,b) in row:
        yy,xx=np.where(a>max(.085,relative*np.percentile(a[a>.08],85)))
        boxes.append([int(x+xx.min()),int(x+xx.max()+1)])
    return [b[0]-a[1] for a,b in zip(boxes,boxes[1:])]


def main():
    rec=check_frozen();rows=extract()
    pred=load_trace(TRANSFER/"glyphs.npz")
    result=metrics(pred,rows)
    result.update(source_sha256=SHA,original_sha256=rec["full"],trace_sha256=sha(LAB/"observed.npz"),
                  sensitivities={str(t):[threshold_gaps(row,t) for row in rows] for t in (.34,.42,.50)})
    save_score(LAB/"blind.json",result)
    p,rr=result["pred"],result["real"]
    print("widths",p["width"],[r["width"] for r in rr],result["errors"])
    for i in range(len(TEXT)-1):print(TEXT[i:i+2],p["gaps"][i],[r["gaps"][i] for r in rr])
    for i in (1,4,7,9):print("height/axis",i,p["heights"][i],[r["heights"][i] for r in rr],
                              round(p["axes"][str(i)],1),[round(r["axes"][str(i)],1) for r in rr])

if __name__=="__main__":main()
