"""Register the sideways photo on the paper plane and read its five Chinese lines."""
import json
from shutil import copyfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from division_measure import OLD_RULES
from ink_samples import FILES, OLD, ROOT, attenuation, clean, image_for
from numbered_measure import soft_components
from operator_study import scene
from percent_measure import nearby_strokes
from reversed_probability_measure import LAB as PREVIOUS, PHOTO as PREVIOUS_PHOTO, RULERS as PREVIOUS_RULERS
from round2_extract import curved_seam
from round2_figures import font
from round2_freeze import dump_trace, sha
from round3_score import ink_box, load_trace
from round3_register import features
from round6_prediction import LAB as FROZEN, TEXT, freeze

LAB=ROOT/"round6"
PHOTO=OLD/"round6-chinese-writing.jpg"
SOURCE = FILES / "round6-chinese-writing.jpg"
DIGEST="1c80f282b83898b72ee12e93eb1a2e966f3f389b54691489c6c87a4bc29f6ba4"
NATIVE=(36,936,454,1204)
# Guides in the upright camera image. The paths follow the lightest paper between lines.
GUIDE_X=(36,82,122,183,221,274,327,387,436,454)
GUIDES=[
 (981,979,968,964,962,953,952,948,946,946),
 (1028,1023,1018,1013,1010,1006,1001,997,994,994),
 (1068,1065,1063,1054,1050,1047,1040,1034,1031,1031),
 (1108,1106,1103,1097,1091,1087,1082,1072,1070,1070),
 (1147,1146,1142,1136,1131,1127,1117,1110,1105,1105),
 (1193,1191,1184,1178,1174,1171,1167,1156,1147,1147),
]
# A component with several pieces (e.g. 小 or 边) has more than one anchor when
# needed. Native horizontal locations identify complete pen marks within each line.
ANCHORS=[
 [(62,72),(86,),(108,121),(146,),(178,189),(209,220),(242,),(265,278),(297,),(321,),(347,356),(376,),(410,)],
 [(63,71),(85,),(109,125),(148,),(176,190),(208,214),(245,),(272,),(301,),(325,),(347,359),(383,),(412,426)],
 [(66,73),(89,),(111,125),(150,),(177,190),(210,218),(240,),(268,281),(305,),(330,),(357,),(387,),(419,)],
 [(66,74),(89,),(111,125),(151,),(178,191),(209,216),(238,),(274,),(305,),(332,),(363,),(389,),(423,)],
 [(70,76),(91,),(115,128),(154,),(183,195),(212,220),(237,),(277,),(307,),(335,),(361,371),(390,),(416,433)],
]


def verify_seal():
    freeze()
    record=json.loads((FROZEN/"prediction.json").read_text(encoding="utf8"))
    row=load_trace(FROZEN/"glyphs.npz")
    assert [ink_box(v) for v in row]==record["boxes"] and "".join(v[0] for v in row)==TEXT
    return record,row


def registered_map(photo):
    # Align using the most recent photograph of this very sheet. At the bottom
    # left reserve the neighboring old probability block for an independent check.
    ref=Image.open(OLD/"expressions-writing.jpg").convert("RGB")
    previous=Image.open(PREVIOUS_PHOTO).convert("RGB")
    old_pose=np.array(json.loads((PREVIOUS/"source.json").read_text(encoding="utf8"))["registration"]["transform"])
    old_regions=[(55,86,536,235),(50,260,1155,733),(54,737,815,960),(48,1564,1185,1675)]
    new_regions=[(61,137,524,268),(49,291,1118,747),(43,732,788,972),(44,1555,1135,1624)]
    new_rules=((56,274,1132,301),(48,1575,1124,1558))
    def corners(rules):
        return np.float32([pair for l,t,r,b in rules for pair in ((l,t),(r,b))])
    coarse=cv2.getPerspectiveTransform(corners(PREVIOUS_RULERS),corners(new_rules))
    f,d=features(previous,old_regions);g,e=features(photo,new_regions)
    def neighbors(a,b):
        return {m.queryIdx:m.trainIdx for m,n in cv2.BFMatcher().knnMatch(a,b,k=2) if m.distance<.65*n.distance}
    forward,back=neighbors(d,e),neighbors(e,d)
    pairs=np.array([(f[i].pt,g[j].pt) for i,j in forward.items() if back.get(j)==i],np.float32)
    _,idx=np.unique(np.round(pairs[:,0]),axis=0,return_index=True)
    a,b=pairs[idx,0],pairs[idx,1]
    # Compare locations against the printed rulers before using a descriptor match.
    # This prevents the same symbol on a different line from becoming a landmark.
    plausible=np.linalg.norm(cv2.perspectiveTransform(a[None],coarse)[0]-b,axis=1)<22
    a,b=a[plausible],b[plausible];px,py=a.T
    near=(px<429)&(py>745)&(py<959)
    held=near|((np.floor(px/72)+np.floor(py/67))%5==4)
    cv2.setRNGSeed(630);h,inliers=cv2.findHomography(a[~held],b[~held],cv2.RANSAC,2.6,maxIters=15000,confidence=.999)
    assert h is not None and inliers.sum()>170 and near.sum()>25
    error=np.linalg.norm(cv2.perspectiveTransform(a[None],h)[0]-b,axis=1)
    def info(mask):
        return {"count":int(mask.sum()),"median_px":float(np.median(error[mask])),"p90_px":float(np.percentile(error[mask],90))}
    pose=h@old_pose
    reg={"fit":int(inliers.sum()),"nearby":info(near),"held":info(held),"transform":pose.tolist()}
    assert reg["nearby"]["p90_px"]<3,reg
    points=[(x,y) for x in (87,132,189,270,310,354,386) for y in (778,822,865,909,944)]
    points.extend((x,y) for x in (498,533,569,595,620) for y in (750,789,825,862,904))
    reg["near_writing"]=nearby_strokes(photo,pose,previous_photo=PREVIOUS_PHOTO,previous_lab=PREVIOUS,points=points)
    assert .97<reg["near_writing"]["median_scale_ratio"]<1.03
    _,base=scene(ref,"reference",OLD_RULES)
    direct,_=scene(photo,"upright",new_rules)
    reg["ruler_p90_px"]=direct["ruler_hold_p90_px"]
    return cv2.perspectiveTransform(base.reshape(1,-1,2),pose).reshape(base.shape),reg


def source_plane():
    LAB.mkdir(exist_ok=True)
    if not PHOTO.exists():copyfile(SOURCE,PHOTO)
    assert sha(SOURCE)==sha(PHOTO)==DIGEST
    with Image.open(PHOTO) as raw:
        assert raw.size==(1706,1280)
        photo=ImageOps.exif_transpose(raw).convert("RGB").transpose(Image.Transpose.ROTATE_90)
    mapping,reg=registered_map(photo)
    pad=60
    tangent=(mapping[:,5]-mapping[:,0])/5
    mapping=np.concatenate((mapping[:,:1]+np.arange(-pad,0,dtype=np.float32)[None,:,None]*tangent[:,None],mapping),axis=1)
    flat=Image.fromarray(cv2.remap(np.asarray(photo),mapping,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE))
    mx,my=mapping.transpose(2,0,1);l,t,r,b=NATIVE
    region=(mx>=l)&(mx<r)&(my>=t)&(my<b)
    yy,xx=np.where(region);x0,y0=xx.min(),yy.min();win=np.s_[y0:yy.max()+1,x0:xx.max()+1]
    x,y=mx[win],my[win];ink=clean(np.where(region[win],attenuation(flat)[win],0))
    native=attenuation(photo)[t:b,l:r];cols=np.arange(l,r)
    paths=[curved_seam(native,np.interp(cols,GUIDE_X,guide)-t,radius=5)+t for guide in GUIDES]
    edges=[np.interp(x,cols,path) for path in paths]
    reg["photo_sha256"]=DIGEST;reg["source_orientation"]="90 degrees counterclockwise"
    return photo,ink,x,y,edges,(int(x0-pad),int(y0)),reg,paths


def assign(ink,x,y,band,anchors,index,threshold):
    core=(ink>threshold)&band
    count,cc,extended=soft_components(core)
    centers=np.array([v for group in anchors for v in group])
    ids=np.array([i+1 for i,group in enumerate(anchors) for _ in group])
    labels=np.zeros(count,np.int16)
    for k in range(1,count):
        cx=np.median(x[cc==k])
        labels[k]=ids[np.argmin(np.abs(centers-cx))]
    owners=labels[extended]
    if index==3:
        # The hook on the right of 小 runs into the crossbar of 车. Keep the complete
        # union for row measurements. Individual contours of these two are unscored.
        boundary=np.interp(y,[1100,1116,1125,1132,1147],[77.5,77.5,77.5,78,78])
        pair=band&(x<101)
        owners=np.where(pair,np.where(x<boundary,1,2),owners)
    return np.where(band,owners,0)


def extract():
    _,original=verify_seal()
    photo,ink,x,y,edges,(x0,y0),reg,paths=source_plane()
    rows=[];totals=np.zeros_like(ink);rows_audit=[];cells=[]
    diagnostics=Image.new("RGB",(13*64+35,5*80+54),"#fafbf8");draw=ImageDraw.Draw(diagnostics)
    for j,ch in enumerate(TEXT):draw.text((42+j*64,23),ch,anchor="mm",font=font(18),fill="#254237")
    for i,anchors in enumerate(ANCHORS):
        selected=(y>=edges[i])&(y<edges[i+1])
        owners=assign(ink,x,y,selected,anchors,i,.32)
        alternate=assign(ink,x,y,selected,anchors,i,.42)
        core=selected&(ink>.45)
        rows_audit.append(float(np.mean(owners[core]!=alternate[core])))
        row=[];top=47+80*i
        draw.text((11,top+31),str(i+1),anchor="mm",font=font(14),fill="#355e4c")
        for j,ch in enumerate(TEXT):
            piece=np.where(owners==j+1,ink,0)
            ys,xs=np.where(piece>.018)
            l=max(0,xs.min()-1);r=min(piece.shape[1],xs.max()+2)
            t=max(0,ys.min()-1);b=min(piece.shape[0],ys.max()+2)
            token=(ch,piece[t:b,l:r],[int(x0+l),int(y0+t),int(x0+r),int(y0+b)])
            row.append(token);box=ink_box(token)
            assert 3<=box[2]-box[0]<=55 and 5<=box[3]-box[1]<=55,(i,ch,box)
            np.maximum(totals,piece,out=totals)
            thumb=image_for(token[1],1.1);thumb.thumbnail((47,46))
            render=thumb.resize((round(thumb.width*1.2),round(thumb.height*1.2)),Image.Resampling.LANCZOS)
            diagnostics.paste(render,(42+j*64-render.width//2,top+30-render.height//2))
            cells.append(dict(row=i+1,c=ch,box=box))
        rows.append(row)
    support=(y>=edges[0])&(y<edges[-1])
    missing=int(np.count_nonzero((ink>.11)&support&(totals<.11)))
    assert missing==0
    diagnostics.save(LAB/"segments.png")
    l,t,r,b=NATIVE;crop=photo.crop(NATIVE);cut=ImageDraw.Draw(crop)
    for path in paths[1:-1]:cut.line([(j,int(v-t)) for j,v in enumerate(path)],fill="#c28667")
    crop.resize((2*crop.width,2*crop.height),Image.Resampling.LANCZOS).save(LAB/"rows-check.png")
    photo.crop((45,957,448,1187)).save(LAB/"native-lines.png")
    dump_trace(LAB/"observed.npz",[item for row in rows for item in row])
    reg.update(cells=cells,core_disagreements=rows_audit,uncovered_pixels=missing)
    (LAB/"source.json").write_text(json.dumps(reg,ensure_ascii=False,indent=2),encoding="utf8")
    print("registration",reg["held"],reg["nearby"],reg["near_writing"],"core",rows_audit)
    return original,rows


if __name__=="__main__":
    cv2.setNumThreads(2)
    extract()
