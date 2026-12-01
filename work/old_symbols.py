"""Verified examples in the user's probability notes, with source coordinates and writing baseline."""
import json
from PIL import Image,ImageDraw
import cv2
import numpy as np
from ink_samples import ROOT,OLD,attenuation,crop_ink,image_for
from paper_render import mask_data
from round2_figures import font

DIR=ROOT/"symbols"
# (token, source page, native crop, baseline of that line)
ROIS=[
    ("A",1,(323,315,365,371),370),("A",1,(327,390,365,445),444),
    ("B",1,(684,319,718,371),370),("B",1,(623,390,659,443),444),
    ("{",1,(191,542,232,589),590),("}",1,(1106,539,1131,588),590),
    ("(",1,(228,544,253,589),590),(")",1,(512,543,537,587),590),
    ("∪",1,(616,914,647,955),955),("∩",1,(325,1051,356,1097),1100),
    ("①",2,(61,451,101,494),494),("②",2,(51,520,105,567),567),
    ("≤",2,(953,375,989,414),420),("≤",2,(1086,386,1119,417),420),
    ("+",2,(522,452,546,490),494),("−",2,(622,461,646,480),494),
    ("%",4,(264,308,302,348),350),("%",4,(747,309,791,349),350),
    ("⇒",4,(311,310,350,347),350),("⇒",4,(311,382,350,418),418),
    (">",4,(716,391,737,415),418),(",",1,(366,563,380,578),576)]

# Select only the ink components identified in the source photograph.
ANCHORS={4:[(215,563)],5:[(1120,555)],6:[(235,565)],7:[(528,559)],
         8:[(628,942)],12:[(976,387),(962,407)],14:[(532,471)],
         16:[(281,321),(286,333)],17:[(773,319),(770,332),(772,344)]}

def selected_ink(field,box,anchors):
    l,t,r,b=box;patch=field[t:b,l:r]
    if not anchors:return patch
    count,labels,stats,_=cv2.connectedComponentsWithStats(np.uint8(patch>.21),8)
    ids=np.flatnonzero((np.arange(count)>0) & (stats[:,cv2.CC_STAT_AREA]>=8))
    selected=set()
    for x,y in anchors:
        def distance(label):
            yy,xx=np.where(labels==label)
            return np.min((xx+l-x)**2+(yy+t-y)**2)
        selected.add(min(ids,key=distance))
    keep=cv2.dilate(np.uint8(np.isin(labels,list(selected))),np.ones((3,3),np.uint8))
    return patch*keep


def build():
    DIR.mkdir(exist_ok=True)
    pages={i:attenuation(Image.open(OLD/f"prob-{i}.png")) for i in {r[1] for r in ROIS}}
    bank={};bottom={};provenance=[]
    board=Image.new("RGB",(7*119,((len(ROIS)+6)//7)*99),"#f6f7f3");d=ImageDraw.Draw(board)
    for i,(ch,page,box,base) in enumerate(ROIS):
        patch=selected_ink(pages[page],box,ANCHORS.get(i))
        a,bb=crop_ink(patch,(0,0,patch.shape[1],patch.shape[0]))
        bb=[bb[0]+box[0],bb[1]+box[1],bb[2]+box[0],bb[3]+box[1]]
        a=cv2.resize(a,(max(2,round(a.shape[1]*.72)),max(2,round(a.shape[0]*.72))),interpolation=cv2.INTER_AREA)
        offset=round((bb[3]-base)*.72)
        bank.setdefault(ch,[]).append(mask_data(a));bottom.setdefault(ch,[]).append(offset)
        provenance.append({"token":ch,"page":f"prob-{page}.png","crop":box,"ink_box":bb,"baseline":base,"scale":.72})
        x=(i%7)*119;y=(i//7)*99
        im=image_for(a,1.28);im=im.resize((round(im.width*1.3),round(im.height*1.3)),Image.Resampling.BICUBIC)
        board.paste(im,(x+8,y+5));d.text((x+9,y+65),ch+"  P"+str(page),font=font(15),fill="#28503e")
    (DIR/"old-samples.json").write_text(json.dumps({"bank":bank,"bottom":bottom,"provenance":provenance},ensure_ascii=False,separators=(",",":")),encoding="utf8")
    board.save(DIR/"old-samples-check.png")
    print(len(bank),"tokens",len(ROIS),"specimens",list(bank))


if __name__=="__main__":build()
