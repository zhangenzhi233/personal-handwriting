"""Review raw strokes, ownership, and the left margin at five repetitions."""
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from round4_extract import extract
from round4_register import LAB
from ink_samples import attenuation

def main():
    raw=Image.open(LAB/'canonical.png').convert('RGB')
    f=ImageFont.truetype("arial.ttf",12)
    view=Image.new('RGB',(1290,855),'#fcfbf7');d=ImageDraw.Draw(view)
    for i,row in enumerate(extract()):
        y=171*i
        for group,offset,scale in [(row[:3],12,2.6),(row[7:11],526,2.35)]:
            l=min(t[2][0] for t in group)-2;r=max(t[2][2] for t in group)+2
            t=min(q[2][1] for q in group)-2;b=max(q[2][3] for q in group)+2
            im=np.full((b-t,r-l,3),255.)
            for j,(_,m,(x,yy,rx,by)) in enumerate(group):
                color=np.array([(16,106,75),(159,77,39),(43,83,148),(138,56,135)][j])
                region=im[yy-t:by-t,x-l:rx-l]
                np.minimum(region,255-np.minimum(1,m[:,:,None]/.55)*(255-color),out=region)
            left=raw.crop((l,t,r,b));colored=Image.fromarray(im.astype(np.uint8))
            size=(round((r-l)*scale),round((b-t)*scale))
            view.paste(left.resize(size,Image.Resampling.NEAREST),(offset,y+24))
            view.paste(colored.resize(size,Image.Resampling.NEAREST),(offset+size[0]+6,y+24))
            for x in range(l,r):
                if x%10:continue
                xx=offset+round((x-l)*scale)
                d.text((xx-6,y+3),str(x),font=f,fill='#674236')
            d.text((offset,y+size[1]+27),f'row {i+1}   x={l} y={t}',font=f,fill='#2a4c3e')
    view.save(LAB/'edge-review.png')

if __name__=='__main__':main()
