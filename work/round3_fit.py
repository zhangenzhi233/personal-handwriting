"""Calibrate from rows 1 and 2 after scoring the unchanged prediction against all five."""
from collections import defaultdict
import json
import numpy as np
import cv2
from paper_render import mask_data
from experiment import write_one
from round3_extract import extract
from round3_register import LAB
from round3_score import joint,ordered,valid_pair
from round3_prediction import TEXT

def word_variants(entries):
    whole,parts=joint(entries)
    h,w=whole.shape
    variants=[];descriptions=[]
    for sx,sy in ((.98,1.01),(1.0,1.0),(1.025,.98)):
        size=(round(w*sx),round(h*sy))
        masks=[cv2.resize(m,size,interpolation=cv2.INTER_LINEAR).clip(0,1) for m in parts]
        union=np.maximum.reduce(masks)
        variants.append(mask_data(union))
        item=[]
        for (c,_,_),a in zip(entries,masks):
            ys,xs=np.where(a>.0003)
            x,y=int(xs.min()),int(ys.min());ex,ey=int(xs.max()+1),int(ys.max()+1)
            item.append({'c':c,'x':x,'y':y,'png':mask_data(a[y:ey,x:ex])})
        descriptions.append(item)
    return variants,descriptions

def fit():
    assert (LAB/'blind-results.json').exists()
    rng=np.random.default_rng(314602);bank=defaultdict(list);bottom=defaultdict(list)
    pair=defaultdict(list);opening=defaultdict(list);fallback=defaultdict(list)
    joint_masks=[];joint_parts=[]
    for k,row in enumerate(extract([0,1])):
        data=ordered(row)
        mid=float(np.median([b[3] for c,_,b in data.values() if c!='，']))
        for c,a,b in data.values():
            bank[c].append(a);bottom[c].append(b[3]-mid)
        for i in range(len(TEXT)-1):
            if not valid_pair(k,i):continue
            c,_,b=data[i];d,_,v=data[i+1];gap=v[0]-b[2]
            if i==0:opening[c+d].append(gap)
            else:pair[c+d].append(gap)
            group='aftercomma' if c=='，' else 'comma' if d=='，' else 'normal'
            fallback[group].append(gap)
        vv,pts=word_variants([data[4],data[5]])
        joint_masks.extend(vv);joint_parts.extend(pts)
        bottom['驶过'].append(max(data[4][2][3],data[5][2][3])-mid)
    glyphs={c:[mask_data(write_one(samples,rng)) for _ in range(8)] for c,samples in bank.items()}
    glyphs['驶过']=joint_masks
    assert len(set(glyphs['慢']))>=4
    db={'training_rows':[1,2],'bank':glyphs,'joined':{'驶过':joint_parts},'vary_repeats':True,
        'spacing':{'bottom':dict(bottom),'pairs':dict(pair),'opening':dict(opening),**dict(fallback)}}
    (LAB/'profile.json').write_text(json.dumps(db,ensure_ascii=False,separators=(',',':')),encoding='utf8')
    print('trained',list(bank),'opening',dict(opening),'coupled variants',len(joint_masks))

if __name__=='__main__':fit()
