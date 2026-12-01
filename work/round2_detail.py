import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from round2_geometry import LAB
from round2_extract import extract
from ink_samples import FONT, attenuation
from paper_render import OUT

def font(n):
    return ImageFont.truetype(FONT,n)

def plane(row,c,rect):
    ch,mask,(l,t,r,b)=next(tok for tok in row if tok[0]==c)
    out=np.zeros((rect[3]-rect[1],rect[2]-rect[0]),np.float32)
    out[t-rect[1]:b-rect[1],l-rect[0]:r-rect[0]]=mask
    return out

def draw_detail():
    im=Image.open(LAB/'canonical.png').convert('RGB');source=attenuation(im)
    board=Image.new('RGB',(790,845),'#faf9f5');d=ImageDraw.Draw(board)
    d.text((31,19),'“小车”逐笔分割',font=font(30),fill='#203a33')
    d.text((32,66),'五遍都保留“小”的右点，以及“车”向左伸出的长横。',font=font(17),fill='#52645d')
    for x,label in [(32,'遍次'),(103,'原图局部'),(300,'分割位置'),(520,'小'),(665,'车')]:
        d.text((x,115),label,font=font(19),fill='#25443a')
    rows=extract('A')
    dots=[(690,367),(692,426),(692,478),(694,526),(698,578)]
    bars=[(688,377),(695,434),(696,482),(699,532),(705,586)]
    checks=[]
    for i,row in enumerate(rows):
        pair=[entry for entry in row if entry[0] in '小车']
        left=min(q[2][0] for q in pair)-3;top=min(q[2][1] for q in pair)-3
        rect=(left,top,max(q[2][2] for q in pair)+1,max(q[2][3] for q in pair)+3)
        a=plane(pair,'小',rect);b=plane(pair,'车',rect);real=source[rect[1]:rect[3],rect[0]:rect[2]]
        # Only the neighborhood of the 小/车 boundary is being audited here.
        xs=np.arange(rect[0],rect[2])[None,:]
        dark=(real>.23)&(xs>=min(dots[i][0],bars[i][0])-6)&(xs<=max(dots[i][0],bars[i][0])+6)
        coverage=float(((np.maximum(a,b)>.12)&dark).sum()/max(1,dark.sum()))
        def value(arr,p):return float(arr[p[1]-top,p[0]-left])
        assert coverage>=.97 and np.count_nonzero((a>.10)&(b>.10))==0,(i,coverage)
        assert value(a,dots[i])>.16 and value(b,dots[i])<.05,(i,dots[i])
        assert value(b,bars[i])>.16 and value(a,bars[i])<.05,(i,bars[i])
        checks.append({'row':i+1,'coverage':coverage,'right_dot_in_small':value(a,dots[i]),'long_bar_in_car':value(b,bars[i])})
        image=im.crop(rect)
        def layer(ink,color):
            strength=np.clip(ink/.55,0,1)[:,:,None]
            return np.uint8(np.rint(255-strength*(255-np.array(color))))
        aa=layer(a,(22,106,82));bb=layer(b,(136,64,35))
        colors=Image.fromarray(np.minimum(aa,bb))
        single_a=Image.fromarray(layer(a,(34,36,32)));single_b=Image.fromarray(layer(b,(34,36,32)))
        y=152+i*134;d.line((30,y-5,759,y-5),fill='#d7dfd7')
        d.text((39,y+41),str(i+1),font=font(22),fill='#58695d')
        for cx,tile,bounds in [(178,image,None),(386,colors,None),(541,single_a,a),(688,single_b,b)]:
            if bounds is not None:
                ys,xs=np.where(bounds>.08)
                tile=tile.crop((max(0,xs.min()-1),0,min(tile.width,xs.max()+2),tile.height))
            zoom=2.55;w,h=round(tile.width*zoom),round(tile.height*zoom)
            patch=tile.resize((w,h),Image.Resampling.BICUBIC)
            board.paste(patch,(cx-w//2,y+60-h//2))
    board.save(OUT/'小与车五遍分割核对.png',optimize=True)
    (LAB/'small-car-check.json').write_text(json.dumps(checks,indent=2),encoding='utf8')
    print(checks)
if __name__=='__main__':draw_detail()
