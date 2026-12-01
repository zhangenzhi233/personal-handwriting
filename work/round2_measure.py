import json
from itertools import combinations
import cv2
import numpy as np
from PIL import Image
from experiment import outline_pair,bound_mask
from ink_samples import OLD,gray,attenuation
from round2_geometry import LAB,paper_map
from round2_extract import extract
from round2_freeze import read_trace,sha

def chars(row):
    return {c:a for c,a,b in row if '\u4e00'<=c<='\u9fff'}

def distance_group(pred_rows,real_rows,labels):
    out={}
    for c in labels:
        out[c]=float(np.mean([outline_pair(chars(pred)[c],chars(real)[c]) for pred in pred_rows for real in real_rows]))
    return out

def human_pairs(rows,labels):
    return {c:float(np.mean([outline_pair(chars(p)[c],chars(q)[c]) for p,q in combinations(rows,2)])) for c in labels}

def span(row):
    extents=[]
    for c,a,box in row:
        if c=='。':continue
        l,t,r,b=bound_mask(a);extents.append((box[0]+l,box[0]+r))
    return max(right for left,right in extents)-min(left for left,right in extents)

def shape_stats(before,after,human):
    entries={c:[before[c],after[c],human[c]] for c in before}
    return {'average':np.mean(list(entries.values()),axis=0).tolist(),'chars':entries}

def photo_stats():
    old=Image.open(OLD/'calibration-chinese.jpg').convert('RGB')
    m=paper_map(old)
    old=Image.fromarray(cv2.remap(np.asarray(old),m[:,:,0],m[:,:,1],cv2.INTER_CUBIC))
    new=Image.open(LAB/'canonical.png').convert('RGB')
    g0,g1=gray(old),gray(new);a0,a1=attenuation(old),attenuation(new)
    pans=[]
    # Same physical unprinted patches. Exclude observed ink, use median luminance.
    for x in (125,335,710,965):
        for y in (405,645,925,1170):
            s=np.s_[y-20:y+21,x-20:x+21]
            if max((a0[s]>.10).mean(),(a1[s]>.10).mean())>.003:continue
            pans.append({'xy':[x,y],'before':round(float(np.median(g0[s])),1),'after':round(float(np.median(g1[s])),1)})
    delta=[p['after']-p['before'] for p in pans]
    return {'paper_patches':pans,'luminance_change_range':[round(min(delta),1),round(max(delta),1)]}

def main():
    cv2.setNumThreads(1)
    manifest=json.loads((LAB/'post-manifest.json').read_text(encoding='utf8'))
    for key,q in manifest['renders'].items():
        assert q['trace']==sha(LAB/('post-'+key+'.npz'))
        assert q['render']==sha(LAB/('post-'+key+'.png'))
    sets={'A':extract('A'),'B':extract('B')}
    results={'counts':{},'groups':{},'widths':{},'photo':photo_stats()}
    for key,tags in [('A',('A1','A2')),('B',('B',))]:
        source=sets[key];test=source[2:] if key=='A' else source
        old=[read_trace('pre',tag) for tag in tags];new=[read_trace('post',tag) for tag in tags]
        labels=list(chars(test[0]))
        before=distance_group(old,test,labels);after=distance_group(new,test,labels)
        human=distance_group(source[:2],test,labels) if key=='A' else human_pairs(test,labels)
        groups={'A':labels} if key=='A' else {'B':labels,'B_shared':list('白线了'),'B_new':list('旁的路灯亮')}
        for g,cl in groups.items():
            results['counts'][g]=len(cl)*len(test)
            results['groups'][g]=shape_stats({c:before[c] for c in cl},after,human)
        results['widths'][key]={'pre':[span(r) for r in old],'post':[span(r) for r in new],
                                'observed':[span(r) for r in test]}
    (LAB/'metrics.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
    print('shape',[(k,np.round(v['average'],2))for k,v in results['groups'].items()])
    print('widths',results['widths'],'luminance',results['photo']['luminance_change_range'])
    for g in ('A','B'):
        print(g,[(c,tuple(np.round(row,2))) for c,row in results['groups'][g]['chars'].items()])

if __name__=='__main__':main()
