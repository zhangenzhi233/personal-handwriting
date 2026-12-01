"""Update from only the first two A rows and the pre-existing handwritten references."""
import json
import cv2
import numpy as np
from generate_text import PROFILE, RECENT
from round2_extract import extract
from round2_freeze import read_trace
from chinese_trial import calibrate
from experiment import bound_mask,write_one
from paper_render import mask_data
from write_chinese import sample_view
from probe_styles import thin

def dimensions(a):
    l,t,r,b=bound_mask(a);return b-t,(r-l)/(b-t)

def fit():
    cv2.setNumThreads(1)
    rows=extract('A',[0,1])
    bank,bottom,gaps,groups=calibrate(rows)
    old=[read_trace('pre',k) for k in ('A1','A2')]
    known_before=set('指针向前移动回到原位')
    # Use one observation per distinct character to avoid over-weighting common shapes.
    features=[]
    for c,samples in bank.items():
        if c=='，' or c in known_before:continue
        obs=np.median([dimensions(a) for a in samples],axis=0)
        pred=np.median([dimensions(a) for row in old for t,a,b in row if t==c],axis=0)
        features.append(obs/pred)
    ratios=np.median(features,axis=0)
    # Temper the two-row estimate before applying it to other characters.
    mh,ma=np.sqrt(np.clip(ratios,[.70,.70],[1.30,1.30]))
    rng=np.random.default_rng(29311)
    data={'training':'A1 A2','scale':{'height':float(mh),'aspect':float(ma)},
          'spacing':{'pairs':{u+v:list(map(float,vals)) for (u,v),vals in gaps.items()},
                     'bottom':{c:list(map(float,vals)) for c,vals in bottom.items()},
                     **{k:list(map(float,v)) for k,v in zip(('normal','comma','aftercomma'),groups)}},
          'bank':{ch:[mask_data(write_one(values,rng)) for _ in range(8)] for ch,values in bank.items()}}
    PROFILE.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')),encoding='utf8')
    labels=[c for c in bank if c!='，']
    recent=np.stack([np.stack([1-thin(sample_view(a)).astype(np.float32) for a in bank[c]]) for c in labels])
    np.savez_compressed(RECENT,chars=np.array(labels),refs=recent)
    print('reference shape',recent.shape,'median ratios',ratios,'applied factors',mh,ma,'small-car gaps',data['spacing']['pairs']['小车'])

if __name__=='__main__':fit()
