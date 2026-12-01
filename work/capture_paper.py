"""Measure the photographed blue stationery and place handwriting in a chosen camera view."""
from functools import lru_cache
from hashlib import sha256
import json

import cv2
import numpy as np
from PIL import Image

from ink_samples import OLD, ROOT
from paper_render import projected_ink, render, srgb_to_linear
from review_pages import N, PITCH, W, normalize


REVIEW = ("review-blank", "review-page1", "review-page2", "review-page3")
PRACTICE = tuple(f"round{n}-writing" for n in range(8, 14))
SHOTS = REVIEW + PRACTICE
# Known writing areas in each original. Units are printed lines and rectified pixels.
# A little space past the rule ends includes strokes extending into the paper margin.
ZONES = {
    "review-blank": (), "review-page1": ((1,18,-24,W+55),),
    "review-page2": ((1,18,-24,W+55),), "review-page3": ((1,7,-24,W+55),),
    "round8-writing": ((1,5,-15,518),), "round9-writing": ((1,10,-22,555),),
    "round10-writing": ((1,5,-22,W+13),(6,10,-22,555)),
    "round11-writing": ((1,10,-22,W+13),),
    "round12-writing": ((1,10,-22,W+13),(11,15,-22,555)),
    "round13-writing": ((1,15,-22,W+13),),
}


def geometry_for(name):
    if name not in SHOTS:
        raise ValueError("未知的信纸照片 "+str(name))
    if name in REVIEW:
        path = ROOT/"round7"/(name.split("-")[1]+"-geometry.json")
        return json.loads(path.read_text(encoding="utf8"))
    folder = name.split("-")[0]
    path = ROOT/folder/("geometry.json" if folder=="round8" else "registration.json")
    return json.loads(path.read_text(encoding="utf8"))["geometry"]


def xy(g, u, row):
    """A ruled-paper coordinate (u in pixels, row in line pitches) in the photograph."""
    u = np.asarray(u, dtype=float)/W
    j = int(np.clip(np.floor(row), 0, N-1))
    f = row-j
    left, right = [np.interp(row/N, [0,1], g[side]) for side in ("left","right")]
    y = (1-f)*np.interp(u,g["x"],g["rules"][j]) + f*np.interp(u,g["x"],g["rules"][j+1])
    return left+u*(right-left), y


def inspect_capture(name, photo, g):
    flat = normalize(photo,g)
    # Measure local paper colour from the upper blank part between the blue lines.
    # A grid retains the position of the shadows; the median excludes isolated pen strokes.
    field = []
    for rr in np.array_split(np.arange(1,19),6):
        pixels = np.concatenate([flat[r*PITCH+4:r*PITCH+17,18:-18] for r in rr])
        field.append([np.median(cell,axis=(0,1)).astype(int).tolist() for cell in np.array_split(pixels,8,axis=1)])
    field = np.asarray(field)
    lum = field @ np.array([.2126,.7152,.0722])
    left,right = np.asarray(g["left"]),np.asarray(g["right"])
    top,bot = np.array(g["rules"])[[0,-1]]
    def angle(a,w):
        return round(float(np.degrees(np.arctan2(a[-1]-a[0],w))),2)
    quad = [[left[0],top[0]],[right[0],top[-1]],[right[1],bot[-1]],[left[1],bot[0]]]
    return dict(source=(OLD/(name+".jpg")).name, sha256=sha256((OLD/(name+".jpg")).read_bytes()).hexdigest(),
                size=list(photo.size), rule_corners_xy=np.round(quad,2).tolist(),
                top_angle_deg=angle(top,right[0]-left[0]), bottom_angle_deg=angle(bot,right[1]-left[1]),
                bottom_to_top_width=round(float((right[1]-left[1])/(right[0]-left[0])),4),
                rule_fit_p90_px=round(g["ruler_hold_p90_px"],3),
                field_rgb=field.tolist(), paper_red_minus_blue=int(np.median(field[:,:,0]-field[:,:,2])),
                field_light_range=np.round(np.percentile(lum,[10,90]),1).tolist())


@lru_cache(maxsize=1)
def measurements():
    stats={}
    for name in SHOTS:
        with Image.open(OLD/(name+".jpg")) as source:
            stats[name]=inspect_capture(name,source.convert("RGB"),geometry_for(name))
    return stats


def choose_captures(count, seed, candidates=SHOTS):
    """Use each available view once per cycle, keeping consecutive captures distinct."""
    names=list(dict.fromkeys(candidates))
    if count<1 or not names:raise ValueError("至少需要一页和一张实拍信纸。")
    stats=measurements()
    def features(name):
        m=stats[name]; field=np.array(m["field_rgb"],float)
        lum=field @ np.array([.2126,.7152,.0722])
        # Values are in degrees, fractional page width, 8-bit colour and exposure units.
        corners=np.array(m["rule_corners_xy"])
        return np.r_[m["top_angle_deg"]/2,m["bottom_to_top_width"]*10,
                     corners[[0,2]].ravel()/np.array([75,100,75,100]),
                     m["paper_red_minus_blue"]/12,lum.mean()/22,
                     (lum-lum.mean()).ravel()/(10*np.sqrt(lum.size))]
    left=names.copy()
    emb={s:features(s) for s in left}
    rng=np.random.default_rng(seed)
    picked=[left.pop(int(rng.integers(len(left))))]
    cycle=0
    while len(picked)<count:
        if not left:
            left=names.copy(); cycle=len(picked)
        recent=picked[cycle:] or picked[-1:]
        next_name=max(left,key=lambda s:min(np.linalg.norm(emb[s]-emb[t]) for t in recent))
        picked.append(next_name);left.remove(next_name)
    return picked


def paper_light(rgb):
    # Estimate the paper from exposed fibres around each stroke. The local colour
    # follows actual illumination, including shadows which cross the writing area.
    upper=cv2.morphologyEx(rgb,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(21,21)))
    upper=cv2.GaussianBlur(upper,(0,0),3)
    a=rgb.astype("f")
    weight=np.clip((20-(upper-a).mean(axis=2))/13,0,1)
    den=cv2.GaussianBlur(weight,(0,0),8)
    smooth=cv2.GaussianBlur(a*weight[:,:,None],(0,0),8)/np.maximum(den[:,:,None],.015)
    return np.where(den[:,:,None]>.035,smooth,upper).astype("f")


def old_writing_area(name,g,shape):
    area=np.zeros(shape,np.uint8)
    for first,last,l,r in ZONES[name]:
        u=np.linspace(l,r,71)
        a=xy(g,u,first-.93);b=xy(g,u[::-1],last+.24)
        edge=np.concatenate([np.column_stack(a),np.column_stack(b)])
        cv2.fillPoly(area,[np.rint(edge).astype(np.int32)],1)
    return area.astype(bool)


def rule_background(ratio,light,g):
    """Estimate the original printed line through a pen stroke from nearby clear columns."""
    h,w=ratio.shape[:2];x=np.arange(w);xf=x.astype("f")
    result=light.copy()
    near=np.zeros((h,w),bool)
    chroma=ratio[:,:,2]-ratio[:,:,0]
    offsets=np.arange(-7,7.01,.5,dtype="f")
    for j in range(1,N):
        l,r=[np.interp(j/N,[0,1],g[k]) for k in ("left","right")]
        nominal=np.interp(x,l+np.array(g["x"])*(r-l),g["rules"][j])
        ym=np.rint(nominal).astype(int)
        band=ym+np.arange(-4,5)[:,None]
        c=np.maximum(chroma[band,x]-.045,0)**2
        den=c.sum(axis=0)
        drift=(c*(band-nominal)).sum(axis=0)
        filt=lambda a:cv2.GaussianBlur(a.astype("f")[None,:],(0,0),6)[0]
        center=nominal+np.clip(filt(drift)/np.maximum(.005,filt(den)),-2.4,2.4)
        # The sheet bends smoothly. Overlapping handwriting must not produce
        # a kink at each letter in an otherwise continuous printed rule.
        inside=(x>l+5)&(x<r-5)&(den>.020)
        pos=(x-w/2)/w
        trend=np.polyval(np.polyfit(pos[inside],center[inside],3),pos)
        residual=center-trend
        weight=inside*np.clip(1-(residual/2.5)**2,0,1)
        blur=lambda a:cv2.GaussianBlur(a.astype("f")[None,:],(0,0),28)[0]
        center=trend+blur(residual*weight)/np.maximum(.02,blur(weight))
        mx=np.broadcast_to(xf,(len(offsets),w)).copy()
        strip=cv2.remap(ratio,mx,(center[None,:]+offsets[:,None]).astype("f"),cv2.INTER_LINEAR)
        edge=strip[np.abs(offsets)>=4].mean(axis=2).min(axis=0)
        saturation=(strip[:,:,2]-strip[:,:,0]).max(axis=0)
        strength=np.maximum(1-strip.mean(axis=2),0).sum(axis=0)
        valid=(x>l+7)&(x<r-7)&(edge>.88)&(saturation>.095)
        if valid.sum()<32:
            raise ValueError("蓝色横线可用像素不足，第 "+str(j)+" 行")
        med=np.median(strength[valid])
        valid &= (strength<med*1.42+.25)&(strength>med*.55)
        good=np.flatnonzero(valid)
        knots=np.r_[np.arange(0,w-1,32),w-1]
        profiles=[]
        for k in knots:
            nearest=good[np.argsort(np.abs(good-k))[:47]]
            profiles.append(np.median(strip[:,nearest,:],axis=1))
        profiles=np.asarray(profiles)
        right=np.minimum(np.searchsorted(knots,x,side="right"),len(knots)-1);left=np.maximum(0,right-1)
        frac=((x-knots[left])/np.maximum(1,knots[right]-knots[left]))[:,None,None]
        local=profiles[left]*(1-frac)+profiles[right]*frac
        coverage=np.clip(np.minimum(x-l+.5,r-x+.5),0,1)[:,None]
        for d in range(-7,8):
            y=np.rint(center).astype(int)+d
            coord=np.clip((y-center-offsets[0])*2,0,len(offsets)-1.0001)
            ii=coord.astype(int); ff=(coord-ii)[:,None]
            tone=local[x,ii]*(1-ff)+local[x,ii+1]*ff
            result[y,x]=light[y,x]*(1+(tone-1)*coverage)
            if abs(d)<=6:near[y,x]=True
    return result,near


def paper_grain(rgb,light,g):
    fine=rgb.astype("f")-cv2.GaussianBlur(rgb.astype("f"),(0,0),1.5)
    samples=[]
    for row in range(1,19):
        xs,ys=xy(g,np.arange(55,W-55,35),row-.80)
        for px,py in zip(np.rint(xs).astype(int),np.rint(ys).astype(int)):
            yy=slice(py-7,py+7);xx=slice(px-7,px+7)
            if np.max(np.abs(rgb[yy,xx]-light[yy,xx]))<10:
                samples.append(np.clip(fine[yy,xx],-5,5))
    if not samples:return np.zeros((1,1,3),"f")
    side=min(10,int(np.sqrt(len(samples))))
    ids=np.linspace(0,len(samples)-1,side*side).astype(int)
    return np.vstack([np.hstack([samples[i] for i in row]) for row in ids.reshape(side,side)])


@lru_cache(maxsize=2)
def prepare_capture(name):
    g=geometry_for(name)
    image=Image.open(OLD/(name+".jpg")).convert("RGB");rgb=np.asarray(image)
    if not ZONES[name]:return image,g,dict(restored_pixels=0)
    area=old_writing_area(name,g,rgb.shape[:2])
    light=paper_light(rgb)
    ratio=rgb.astype("f")/np.maximum(light,1)
    expected,near=rule_background(ratio,light,g)
    delta=expected-rgb
    dark=(delta.mean(axis=2)>8.5)|((delta[:,:,2]>13)&(delta[:,:,1]>7))
    blue=np.maximum(ratio[:,:,2]-ratio[:,:,0],0)
    black=1-(ratio[:,:,1]+ratio[:,:,2])*.5-2.8*blue
    lost_blue=(expected[:,:,2]/np.maximum(light[:,:,2],1)-expected[:,:,0]/np.maximum(light[:,:,0],1))-blue
    worn=dark & (~near | (black>.10) | ((lost_blue>.038)&(delta[:,:,2]>8))) & area
    buffer=cv2.dilate(worn.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    feather=cv2.GaussianBlur(buffer.astype("f"),(0,0),1.05)
    blend=np.maximum(buffer,feather)*area
    tile=paper_grain(rgb,light,g)
    h,w=rgb.shape[:2]
    texture=tile[np.arange(h)[:,None]%len(tile),np.arange(w)[None,:]%tile.shape[1]]
    restored=np.clip(np.rint(rgb+blend[:,:,None]*(expected+texture-rgb)),0,255).astype("uint8")
    # The channel balance of real black ink is estimated away from printed blue lines.
    sample=area & ~near & ((1-ratio.mean(axis=2))>.38) & (ratio[:,:,2]-ratio[:,:,0]<.14)
    density=-np.log(np.maximum(srgb_to_linear(rgb[sample]/255),.0001)/np.maximum(srgb_to_linear(light[sample]/255),.0001))
    if len(density)>100:
        g["spectrum"]=np.median(density/np.maximum(.1,density.mean(axis=1,keepdims=True)),axis=0).tolist()
        g["ref_paper"]=float(np.median(light[sample].mean(axis=1))/255)
    core=area & (black>.18) & (delta.mean(axis=2)>24)
    residual=(expected-restored).mean(axis=2)
    stats=dict(restored_pixels=int(np.any(restored!=rgb,axis=2).sum()),original_dark_pixels=int(core.sum()),
               remaining_dark_pixels=int((core & (residual>10)).sum()),ink_colour_samples=int(len(density)))
    return Image.fromarray(restored),g,stats


def render_in_capture(layer,name):
    paper,g,stats=prepare_capture(name)
    # Some photos crop the tip of the lowest printed rules. Move the full block
    # uniformly into view when necessary, preserving the actual inter-character distances.
    lbound,rbound=-W,W
    occupied=np.flatnonzero((layer>.02).any(axis=1))
    if not len(occupied):raise ValueError("正文没有可渲染的墨迹。")
    for y in occupied:
        columns=np.flatnonzero(layer[y]>.02)
        l,r=columns[0],columns[-1]
        left,right=[np.interp(y/(N*PITCH),[0,1],g[s]) for s in ("left","right")]
        unit=(right-left)/W
        lbound=max(lbound,-l,int(np.ceil((12-left)/unit-l)))
        rbound=min(rbound,W-r,int(np.floor((paper.width-13-left)/unit-r)))
    if lbound>rbound:raise ValueError("这个视角会切到正文，请换用另一张拍摄底图。")
    shift=int(np.clip(0,lbound,rbound))
    if shift:
        moved=np.zeros_like(layer)
        if shift>0:moved[:,shift:]=layer[:,:-shift]
        else:moved[:,:shift]=layer[:,-shift:]
        layer=moved
    ink=projected_ink(layer,g)
    result=render(paper,ink,g)
    changed=np.any(np.array(result)!=np.asarray(paper),axis=2)
    assert changed.any() and not np.any(changed & (ink==0))
    y,x=np.where(ink>.02)
    return result,dict(stats,shot=name,shift_x=shift,changed_pixels=int(changed.sum()),
                       ink_bounds=[int(x.min()),int(y.min()),int(x.max()),int(y.max())])
