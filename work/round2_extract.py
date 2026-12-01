"""Extract measured ink and its position in the common paper coordinate system."""
import json
from shutil import copyfile
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ink_samples import attenuation, crop_ink, image_for, intervals, FONT
from chinese_trial import seam
from round2_geometry import LAB, A, B

# Horizontal guides between real lines; a low-ink seam follows each guide.
DIVIDERS={
    'A': [(328,326),(396,395),(451,448),(502,499),(555,550),(612,602)],
    'B': [(611,603),(670,665),(718,708),(769,760),(818,808),(873,861)]}

# Approximate inter-character valleys in the manuscript. Refined along blank pixels.
CUTS={
 'A':[
 [447,485,525,554,571,607,648,667,691,716,752,782,802,831,868],
 [447,493,526,556,579,607,645,669,692,716,751,779,802,833,870],
 [447,488,519,555,577,606,644,670,691,720,751,779,804,833,871],
 [447,487,525,555,577,607,646,671,695,722,753,780,807,839,878],
 [447,489,524,559,577,607,647,670,701,727,759,789,811,844,879]],
 'B':[
 [451,486,516,548,583,617,649,685,715],
 [451,482,514,545,578,618,654,690,720],
 [451,484,518,545,580,620,655,699,725],
 [451,486,519,547,585,628,664,704,733],
 [451,486,521,551,586,631,667,715,739]]}

# The right dot of 小 sits above the long crossbar of 车. Their horizontal
# extents overlap. These row-specific guides pass between the two pen marks.
SMALL_CAR=[
 [(346,694),(369,693),(371,691),(373,688),(376,685),(384,684)],
 [(403,697),(430,696),(431,694),(432,691),(433,689),(448,688)],
 [(454,697),(477,696),(479,695),(480,694),(481,693),(483,692),(493,690)],
 [(509,699),(528,698),(530,697),(531,696),(533,696),(535,694),(546,693)],
 [(556,702),(578,702),(583,702),(585,701),(600,700)]]

def curved_seam(a,guide,radius=7):
    center=np.rint(guide).astype(int)
    offsets=np.arange(-radius,radius+1)
    positions=center[:,None]+offsets
    cost=a[positions,np.arange(a.shape[1])[:,None]]*16+.013*np.abs(offsets)
    prev=cost[0];back=np.zeros(cost.shape,np.int8)
    for col in range(1,len(cost)):
        pad=np.pad(prev,1,constant_values=np.inf)
        cand=np.stack([pad[:-2]+.015,pad[1:-1],pad[2:]+.015])
        back[col]=np.argmin(cand,axis=0)-1
        prev=cost[col]+cand.min(axis=0)
    pos=int(np.argmin(prev));out=np.empty(len(cost),int)
    for col in range(len(cost)-1,-1,-1):
        out[col]=positions[col,pos];pos+=int(back[col,pos])
    return out

def extract(group,indices=range(5),diagnostic=False):
    field=attenuation(Image.open(LAB/'canonical.png'))
    xleft,xright=(450,873) if group=='A' else (455,733)
    first,last=(440,890) if group=='A' else (443,750)
    strip=field[:,first:last]
    cols=np.arange(first,last)
    bounds=[curved_seam(strip,np.interp(cols,[xleft,xright],[l,r])) for l,r in DIVIDERS[group]]
    txt=A if group=='A' else B
    rows=[]
    for i in indices:
        top,bot=bounds[i],bounds[i+1]
        y0=int(top.min());y1=int(bot.max())+1
        ys=np.arange(y0,y1)[:,None]
        s=strip[y0:y1]*((ys>=top)&(ys<bot))
        cuts=CUTS[group][i];lines=[seam(s,k-first) for k in cuts]
        if group=='A':
            anchors=np.asarray(SMALL_CAR[i])
            lines[txt.index('车')]=np.rint(np.interp(ys[:,0],anchors[:,0],anchors[:,1])).astype(int)-first
        if diagnostic:
            zones=intervals(np.max(s,axis=0)>.165)
            print(group,i+1,'islands',[(l+first,r+first) for l,r in zones if r-l>=1])
        tokens=[]
        for c,l,r in zip(txt,lines,lines[1:]):
            li=l.min();ri=r.max()+1
            xx=np.arange(li,ri)[None,:]
            sub=s[:,li:ri]*((xx>=l[:,None])&(xx<r[:,None]))
            mask,box=crop_ink(sub,(0,0,sub.shape[1],sub.shape[0]))
            tokens.append((c,mask,[int(first+li+box[0]),int(y0+box[1]),int(first+li+box[2]),int(y0+box[3])]))
        assert len(tokens)==len(txt)
        rows.append(tokens)
    return rows

def qa():
    f=ImageFont.truetype(FONT,15)
    board=Image.new('RGB',(14*66,10*73),'#ebeeeb');d=ImageDraw.Draw(board)
    for k,group in enumerate(('A','B')):
        for j,row in enumerate(extract(group,diagnostic=True)):
            for i,(ch,a,box) in enumerate(row):
                x=i*66+2;y=(5*k+j)*73+1;p=image_for(a,1.24)
                board.paste(p,(x+(61-p.width)//2,y+2))
                d.text((x+4,y+49),ch,fill='#26433b',font=f)
    board.save(LAB/'segments-qa.png')
    copyfile(LAB/'segments-qa.png',LAB.parent.parent/'outputs'/'第二轮逐字分割.png')

if __name__=='__main__':qa()
