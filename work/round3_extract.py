"""Read the five third-round handwritten lines. Preserve the crossed-out extra glyph."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw,ImageFont
from ink_samples import attenuation, crop_ink, image_for, intervals, FONT
from chinese_trial import seam
from round2_extract import curved_seam
from round3_register import LAB
from round3_prediction import TEXT

LEFT,RIGHT=57,527
DIVIDERS=[(477,472),(544,538),(595,588),(643,637),(693,683),(750,733)]
LABELS=[TEXT[:4]+'×'+TEXT[4:]]+[TEXT]*4
CUTS=[
 [71,104,129,173,213,249,281,317,335,357,378,410,433,461,487,518],
 [71,100,126,164,200,232,259,278,305,317,352,377,406,435,469],
 [71,100,125,165,203,236,268,286,313,324,354,380,411,439,473],
 [67,97,122,167,203,239,268,288,318,327,359,385,417,446,482],
 [67,95,118,160,196,232,262,281,313,325,359,387,419,450,481]]

def strips():
    im=Image.open(LAB/'canonical.png')
    a=attenuation(im)[:,LEFT:RIGHT]
    cols=np.arange(LEFT,RIGHT)
    edges=[curved_seam(a,np.interp(cols,[79,507],[l,r]),radius=6) for l,r in DIVIDERS]
    for u,v in zip(edges,edges[1:]):
        y=int(u.min());z=int(v.max())+1
        yy=np.arange(y,z)[:,None]
        yield y,a[y:z]*((yy>=u)&(yy<v))

def extract(indices=range(5)):
    out=[]
    for i,(y,s) in enumerate(strips()):
        if i not in indices:continue
        lines=[seam(s,k-LEFT) for k in CUTS[i]]
        labels=LABELS[i]
        # On row 3 the possible punctuation joins 停's left sweep. On row 4
        # the upturn is contiguous with 线. Keep the visible ink together.
        if i in (2,3):
            lines.pop(9 if i==2 else 8)
            labels=labels.replace('，','')
        row=[]
        for c,l,r in zip(labels,lines,lines[1:]):
            low=int(l.min());hi=int(r.max()+1);xx=np.arange(low,hi)[None,:]
            piece=s[:,low:hi]*((xx>=l[:,None])&(xx<r[:,None]))
            # Four faint interline pixels from the previous 车 lie above
            # the clear blank band before the third-row character.
            if i==2 and c=='车':
                piece[:max(0,596-y)]=0
            mask,box=crop_ink(piece,(0,0,piece.shape[1],piece.shape[0]))
            row.append((c,mask,[int(LEFT+low+box[0]),int(y+box[1]),int(LEFT+low+box[2]),int(y+box[3])]))
        assert len(row)==len(labels)
        out.append(row)
    return out

def diagnostic():
    f=ImageFont.truetype(FONT,12);rows=list(strips())
    board=Image.new('RGB',(2*(RIGHT-LEFT)+30,5*145),'#f6f5f1');draw=ImageDraw.Draw(board)
    for i,(y,s) in enumerate(rows):
        top=145*i
        d=intervals(np.max(s,axis=0)>.17)
        print(i+1,'islands',[(x+LEFT,z+LEFT) for x,z in d])
        n,lab,stats,cent=cv2.connectedComponentsWithStats((s>.16).astype(np.uint8),8)
        print('components',[(int(x+LEFT),int(t+y),int(x+w+LEFT),int(t+h+y)) for x,t,w,h,num in stats[1:] if num>=3])
        p=image_for(s,1.35).resize((s.shape[1]*2,s.shape[0]*2),Image.Resampling.NEAREST)
        board.paste(p,(12,top+20))
        for X in range(60,511,10):
            xx=12+(X-LEFT)*2
            draw.line((xx,top+15,xx,top+21),fill='#47986b')
            if X%20==0:draw.text((xx-9,top),str(X),font=f,fill='#29473a')
        for k in CUTS[i]:
            xx=12+(k-LEFT)*2
            draw.line((xx,top+25,xx,top+111),fill='#bd8172')
    board.save(LAB/'line-guides.png')

def qa():
    f=ImageFont.truetype(FONT,14)
    sheet=Image.new('RGB',(15*64,5*66),'#edf0ec');d=ImageDraw.Draw(sheet)
    for i,row in enumerate(extract()):
        for j,(ch,mask,b) in enumerate(row):
            col=j+(i>0 and j>=4)+(i in (2,3) and j>=8);x=col*64;y=i*66
            im=image_for(mask,1.25);sheet.paste(im,(x+(64-im.width)//2,y+1))
            d.text((x+21,y+45),ch,font=f,fill='#244436')
    sheet.save(LAB/'seg-qa.png')

if __name__=='__main__':diagnostic();qa()
