"""Segment each of the five fourth-round lines in the common paper coordinates."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ink_samples import attenuation, crop_ink, intervals, image_for, FONT
from chinese_trial import seam
from round2_extract import curved_seam
from round4_register import LAB
from round4_prediction import TEXT

LEFT,RIGHT=61,488
DIVIDERS=[(785,766),(838,826),(884,875),(925,920),(968,962),(1021,1009)]
CUTS=[
 [69,99,124,158,175,197,232,248,287,323,356,384,413,448],
 [69,100,122,154,176,200,230,250,300,336,367,392,422,457],
 [69,98,121,150,173,200,230,250,296,338,372,401,428,459],
 [68,100,120,149,171,200,232,250,302,340,371,401,431,464],
 [68,100,118,148,171,197,234,256,307,342,369,401,433,469]]

def strips():
    field=attenuation(Image.open(LAB/'canonical.png'))[:,LEFT:RIGHT]
    cols=np.arange(LEFT,RIGHT)
    edges=[curved_seam(field,np.interp(cols,[77,463],[l,r]),radius=8) for l,r in DIVIDERS]
    for u,v in zip(edges,edges[1:]):
        y0=int(u.min());y1=int(v.max())+1;ys=np.arange(y0,y1)[:,None]
        yield y0,field[y0:y1]*((ys>=u)&(ys<v))

def paths(i,y,s):
    return [seam(s,k-LEFT) for k in CUTS[i]]

def extract(indices=range(5)):
    rows=[]
    for i,(y,s) in enumerate(strips()):
        if i not in indices:continue
        boundaries=paths(i,y,s);row=[]
        for c,l,r in zip(TEXT,boundaries,boundaries[1:]):
            x=int(l.min());rr=int(r.max())+1
            xx=np.arange(x,rr)[None,:]
            piece=s[:,x:rr]*((xx>=l[:,None])&(xx<r[:,None]))
            ink,bb=crop_ink(piece,(0,0,piece.shape[1],piece.shape[0]))
            row.append((c,ink,[int(x+LEFT+bb[0]),int(y+bb[1]),int(x+LEFT+bb[2]),int(y+bb[3])]))
        assert ''.join(ch for ch,_,_ in row)==TEXT
        rows.append(row)
    return rows

def audit():
    font=ImageFont.truetype(FONT,13)
    board=Image.new('RGB',(2*(RIGHT-LEFT)+32,5*142),'#f5f5ee');draw=ImageDraw.Draw(board)
    for i,(y0,s) in enumerate(strips()):
        top=i*142
        span=intervals(s.max(axis=0)>.16)
        print(i+1,[(x+LEFT,r+LEFT) for x,r in span])
        n,lab,stats,_=cv2.connectedComponentsWithStats(np.uint8(s>.15),8)
        print('cc',[(int(x+LEFT),int(y+y0),int(x+w+LEFT),int(y+h+y0)) for x,y,w,h,area in stats[1:] if area>=4])
        crop=image_for(s,1.3).convert('RGB').resize((s.shape[1]*2,s.shape[0]*2),Image.Resampling.NEAREST)
        cd=ImageDraw.Draw(crop)
        for line in paths(i,y0,s):
            cd.line([(2*int(xx),2*j) for j,xx in enumerate(line)],fill='#cd9787')
        board.paste(crop,(12,top+21))
        for x in range(70,481,10):
            q=12+2*(x-LEFT);draw.line((q,top+15,q,top+20),fill='#43815d')
            if x%20==0:draw.text((q-8,top),str(x),font=font,fill='#344a3f')
    board.save(LAB/'line-guides.png')
    sample=Image.new('RGB',(13*67,5*71),'#eff1ed');d=ImageDraw.Draw(sample)
    for i,row in enumerate(extract()):
        for j,(char,ink,bb) in enumerate(row):
            p=image_for(ink,1.3);x=67*j;y=71*i
            sample.paste(p,(x+(67-p.width)//2,y+1));d.text((x+23,y+48),char,font=font,fill='#274337')
    sample.save(LAB/'segment-check.png')

if __name__=='__main__':audit()
