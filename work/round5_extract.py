"""Assign photographed pen marks to their row and character on the common paper plane."""
import cv2
import numpy as np
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont
from ink_samples import attenuation,crop_ink,intervals,image_for,FONT
from round2_extract import curved_seam
from chinese_trial import seam
from round5_register import LAB
from round5_prediction import TEXT

LEFT,RIGHT=529,1024
COLUMNS=(572,640,710,802,885,969)
DIVIDERS=[
    (878,876,875,868,868,865),
    (925,924,926,918,917,917),
    (970,968,967,962,961,958),
    (1012,1009,1010,1005,1004,997),
    (1049,1050,1050,1047,1046,1040),
    (1098,1098,1100,1097,1097,1094)]
CUTS=[
    [537,565,592,627,665,684,711,745,759,799,834,865,890,923,958,994],
    [538,568,591,630,665,687,714,746,763,805,841,874,898,929,958,995],
    [538,573,593,632,671,691,720,755,769,809,847,876,902,935,964,995],
    [540,574,593,629,668,692,718,753,770,811,850,882,908,940,966,1002],
    [540,577,594,628,660,686,712,750,771,815,851,885,911,941,971,1012]]


@lru_cache(maxsize=1)
def strips():
    field=attenuation(Image.open(LAB/"canonical.png"))[:,LEFT:RIGHT]
    cols=np.arange(LEFT,RIGHT)
    edges=[curved_seam(field,np.interp(cols,COLUMNS,guide),radius=6) for guide in DIVIDERS]
    result=[]
    for u,v in zip(edges,edges[1:]):
        y=int(u.min());end=int(v.max())+1
        ys=np.arange(y,end)[:,None]
        result.append((y,field[y:end]*((ys>=u)&(ys<v))))
    return result


def boundaries(i, strip):
    return [seam(strip,k-LEFT) for k in CUTS[i]]


def extract(indices=range(5)):
    result=[]
    for i in indices:
        y,strip=strips()[i]
        paths=boundaries(i,strip);row=[]
        for char,l,r in zip(TEXT,paths,paths[1:]):
            x=int(l.min());end=int(r.max())+1;xx=np.arange(x,end)[None,:]
            piece=strip[:,x:end]*((xx>=l[:,None])&(xx<r[:,None]))
            mask,box=crop_ink(piece,(0,0,piece.shape[1],piece.shape[0]))
            row.append((char,mask,[LEFT+x+box[0],y+box[1],LEFT+x+box[2],y+box[3]]))
        assert ''.join(c for c,_,_ in row)==TEXT
        result.append(row)
    return result


def inspect_rows():
    f=ImageFont.truetype(FONT,13)
    board=Image.new("RGB",(1023,5*160),"#f7f7f2");draw=ImageDraw.Draw(board)
    for i,(y,s) in enumerate(strips()):
        top=160*i
        raw=image_for(s,1.25).convert("RGB").resize((2*s.shape[1],2*s.shape[0]),Image.Resampling.NEAREST)
        if CUTS:
            marked=ImageDraw.Draw(raw)
            for b in boundaries(i,s):
                marked.line([(int(x)*2,2*j) for j,x in enumerate(b)],fill="#db9b72")
        board.paste(raw,(10,top+23))
        for x in range(540,1024,10):
            k=10+2*(x-LEFT);draw.line((k,top+17,k,top+21),fill="#537963")
            if x%20==0:draw.text((k-9,top),str(x),font=f,fill="#2d5141")
        d=intervals(s.max(axis=0)>.175)
        print(i+1,[(a+LEFT,b+LEFT) for a,b in d])
    board.save(LAB/("line-guides.png" if CUTS else "line-raw.png"))
    if CUTS:
        board=Image.new("RGB",(15*75,5*84),"#eef2ed");draw=ImageDraw.Draw(board)
        for i,row in enumerate(extract()):
            for j,(c,mask,_) in enumerate(row):
                im=image_for(mask,1.28)
                im=im.resize((round(im.width*1.3),round(im.height*1.3)),Image.Resampling.BICUBIC)
                x=j*75;y=i*84
                board.paste(im,(x+(75-im.width)//2,y));draw.text((x+27,y+62),c,font=f,fill="#214937")
        board.save(LAB/"segment-check.png")


if __name__=="__main__":inspect_rows()
