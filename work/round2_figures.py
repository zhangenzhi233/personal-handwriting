import json
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from ink_samples import ROOT,OLD,STUDY,FONT
from round2_geometry import LAB,estimate_rule
from round2_freeze import read_trace
from round2_extract import extract
from generate_text import one_page
from paper_render import OUT,projected_ink,render

COMPARE='两句亲笔与封存预测对照.png'
SAMPLE='新句信纸试写.png'
PHRASE='小车回到白线前，路灯亮了'
def font(size):return ImageFont.truetype(FONT,size)

def assemble(row):
    items=[v for v in row if v[0]!='。']
    l=min(b[0] for _,_,b in items);t=min(b[1] for _,_,b in items)
    r=max(b[2] for _,_,b in items);u=max(b[3] for _,_,b in items)
    out=np.zeros((u-t,r-l),np.float32)
    for char,a,(x,y,x1,y1) in items:
        sub=out[y-t:y1-t,x-l:x1-l]
        np.maximum(sub,a,out=sub)
    return out

def paste_ink(board,ink,x,y,scale):
    im=Image.fromarray(np.uint8(np.rint((1-ink)*255)))
    im=im.resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.BICUBIC)
    board.paste(im,(x,y-im.height//2))

def compare():
    board=Image.new('RGB',(1140,850),'white');d=ImageDraw.Draw(board)
    green='#205641';dark='#263b34';soft='#4f655c';line='#d7dfd9'
    d.text((36,24),'两句亲笔与封存预测对照',font=font(37),fill=dark)
    d.text((38,89),'三行使用相同纸面比例。末尾句号按亲笔省略，字距和高低按各自写法保留。',font=font(20),fill=soft)
    for tag,y,real,txt in [('A1',155,extract('A',[2])[0],'电机转了两圈，小车停在白线前'),
                           ('B',487,extract('B',[0])[0],'白线旁的路灯亮了')]:
        d.line((36,y-10,1100,y-10),fill=line,width=2)
        d.text((38,y),txt,font=font(25),fill=green)
        entries=[('收图前的预测',read_trace('pre',tag)),('校准后的预测',read_trace('post',tag)),('你的亲笔 · '+('第三遍' if tag=='A1' else '第一遍'),real)]
        for i,(label,row) in enumerate(entries):
            mid=y+86+i*86
            d.text((38,mid-15),label,font=font(19),fill=soft)
            paste_ink(board,assemble(row),205,mid,1.67)
    d.line((36,804,1100,804),fill=line,width=2)
    d.text((38,816),'第二句的五遍亲笔全部留作检验。“旁的路灯亮”这五个字由模型推断。',font=font(16),fill=soft)
    board.save(OUT/COMPARE,optimize=True)

def two_angles():
    trace=[]
    one_page(PHRASE,31029,OUT/SAMPLE,trace=trace)
    ink=assemble(trace)
    prev=Image.open(OLD/'calibration-chinese.jpg').convert('RGB')
    cur=Image.open(OLD/'round2-writing.jpg').convert('RGB')
    g=json.loads((STUDY/'scene.json').read_text(encoding='utf8'))['geometry']
    xt,yt=estimate_rule(prev,(55,262,1119,273));xb,yb=estimate_rule(prev,(27,1552,1118,1566))
    prior={**g,'left':[float(xt[0]),float(xb[0])],'right':[float(xt[-1]),float(xb[-1])],
           'x':np.linspace(0,1,len(yt)).tolist(),'top':yt.tolist(),'bot':yb.tolist()}
    layer=np.zeros((g['uv_height']+1,g['uv_width']+1),np.float32)
    x,y=260,990;layer[y:y+ink.shape[0],x:x+ink.shape[1]]=ink
    mask=projected_ink(layer,prior);mat=np.asarray(json.loads((LAB/'geometry.json').read_text(encoding='utf8'))['prior_to_new'])
    newmask=cv2.warpPerspective(mask,mat,cur.size,flags=cv2.INTER_LINEAR)
    patches=[];stats=[]
    for pic,a in [(prev,mask),(cur,newmask)]:
        result=render(pic,a,g);changed=np.any(np.asarray(pic)!=np.asarray(result),axis=2)
        assert int((changed&(a==0)).sum())==0 and int(changed.sum())>1500
        yy,xx=np.where(a>.04)
        box=(int(xx.min()-25),int(yy.min()-23),int(xx.max()+26),int(yy.max()+24))
        patches.append(result.crop(box))
        stats.append({'changed':int(changed.sum()),'outside_mask':int((changed&(a==0)).sum()),'crop':box})
    board=Image.new('RGB',(880,397),'#faf9f5');d=ImageDraw.Draw(board)
    d.text((29,16),'同一句合成笔迹，两次实拍',font=font(29),fill='#283e33')
    for i,(im,label) in enumerate(zip(patches,['较正的视角','这次的斜拍'])):
        y=97+i*152;d.text((30,y+25),label,font=font(20),fill='#3d574b')
        z=1.52;sz=(round(im.width*z),round(im.height*z))
        im=im.resize(sz,Image.Resampling.BICUBIC);board.paste(im,(206,y+48-im.height//2))
    board.save(LAB/'two-photo-views.png',optimize=True)
    (LAB/'photo-test.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
    print('paired photograph validation',stats,flush=True)

if __name__=='__main__':compare();two_angles()
