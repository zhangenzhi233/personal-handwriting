"""Measure a fixed prediction at the original positions, including both occurrences of 慢."""
from itertools import combinations
import json
import cv2
import numpy as np
from PIL import Image
from round3_register import LAB,BLIND
from round3_prediction import TEXT
from round3_extract import extract
from round2_freeze import sha
from experiment import outline_pair,bound_mask

COMMA=TEXT.index('，')
UNCLEAR={2:{9},3:{7}}

def ordered(row):
    tokens=[q for q in row if q[0]!='×']
    has_comma=any(q[0]=='，' for q in tokens)
    indices=[i for i,c in enumerate(TEXT) if has_comma or c!='，']
    assert len(indices)==len(tokens)
    assert all(t[0]==TEXT[i] for i,t in zip(indices,tokens))
    return dict(zip(indices,tokens))

def ink_box(entry):
    _,a,b=entry
    l,t,r,k=bound_mask(a)
    return [int(b[0]+l),int(b[1]+t),int(b[0]+r),int(b[1]+k)]

def joint(tokens):
    l=min(q[2][0] for q in tokens);t=min(q[2][1] for q in tokens)
    r=max(q[2][2] for q in tokens);b=max(q[2][3] for q in tokens)
    combined=np.zeros((b-t,r-l),np.float32);individual=[]
    for _,a,(x,y,ex,ey) in tokens:
        mask=np.zeros_like(combined);mask[y-t:ey-t,x-l:ex-l]=a
        np.maximum(combined,mask,out=combined);individual.append(mask)
    return combined,individual

def bridge(two):
    a,parts=joint(two);result={}
    for th in (.14,.20,.26):
        count,lab=cv2.connectedComponents((a>th).astype(np.uint8),8)
        result[str(th)]=any(all(np.count_nonzero((m>th)&(lab==j))>=10 for m in parts) for j in range(1,count))
    return result

def load_trace(path):
    with np.load(path) as d:
        return [(str(c),d[str(i)].copy(),list(map(int,d['boxes'][i]))) for i,c in enumerate(d['tokens'])]

def layout(row,data):
    boxes={i:ink_box(v) for i,v in data.items()}
    h=float(np.median([b[3]-b[1] for i,b in boxes.items() if i!=COMMA]))
    complete=[ink_box(v) for v in row]
    span=max(b[2] for b in complete)-min(b[0] for b in complete)
    left,rt=boxes[4],boxes[5]
    stats={'width':span,'height_median':h,'width_per_height':span/h,
           'drive_past_span':max(left[2],rt[2])-min(left[0],rt[0]),
           'drive_past_bridge':bridge([data[4],data[5]]),'boxes':boxes,'pairs':{}}
    for i in range(len(TEXT)-1):
        if i not in boxes or i+1 not in boxes:continue
        a,b=boxes[i],boxes[i+1]
        dx=(b[0]+b[2]-a[0]-a[2])/2
        gap=b[0]-a[2]
        stats['pairs'][i]={'edge':gap,'center':dx,'edge_h':gap/h,'center_h':dx/h}
    return stats

def valid_pair(row,i):
    skip=UNCLEAR.get(row,())
    if i in skip or i+1 in skip:return False
    if row in (2,3) and COMMA in (i,i+1):return False
    return not(row==0 and i==3)

def basic(values):
    a=np.asarray(values,dtype=float)
    return dict(count=len(a),median=float(np.median(a)),mean=float(a.mean()),min=float(a.min()),max=float(a.max()))

def score(pred,real,inds):
    p=ordered(pred);ref=layout(pred,p);rows=[ordered(r) for r in real]
    actual=[layout(r,d) for r,d in zip(real,rows)]
    good={i:[k for k in inds if i not in UNCLEAR.get(k,())] for i,c in enumerate(TEXT) if c!='，'}
    shape={};human={};cases=[]
    for i,select in good.items():
        ds=[outline_pair(p[i][1],rows[k][i][1]) for k in select]
        hu=[outline_pair(rows[k][i][1],rows[j][i][1]) for k,j in combinations(select,2)]
        shape[i]=basic(ds);human[i]=basic(hu) if hu else None;cases.extend(ds)
    human_mean=np.average([human[i]['mean'] for i in good],weights=[len(good[i]) for i in good])
    pairs={};center_errors=[];norm_errors=[]
    for i in range(len(TEXT)-1):
        rs=[actual[k]['pairs'][i] for k in inds if valid_pair(k,i)]
        baseline=ref['pairs'][i]
        center_errors.extend(abs(row['center']-baseline['center']) for row in rs)
        norm_errors.extend(abs(row['center_h']-baseline['center_h']) for row in rs)
        pairs[i]={'text':TEXT[i:i+2],'prediction':baseline,
                  'observed':{key:basic([r[key] for r in rs]) for key in baseline},
                  'values':rs,'rows':[k+1 for k in inds if valid_pair(k,i)]}
    slow=[outline_pair(rows[k][2][1],rows[k][3][1]) for k in inds]
    return {'indices':[i+1 for i in inds],'shape_by_position':shape,'human_by_position':human,
       'shape':basic(cases),'human_mean_same_position':float(human_mean),
       'calibrated_mean':float(np.mean([outline_pair(p[i][1],rows[k][i][1]) for i in (0,1,6,7,9,10) for k in good[i]])),
       'inferred_mean':float(np.mean([outline_pair(p[i][1],rows[k][i][1]) for i in (2,3,4,5,11,12,13) for k in good[i]])),
       'pairs':pairs, 'reference':ref, 'actual':{k+1:actual[k] for k in inds},
       'slow_vs_slow':slow,'prediction_slow_vs_slow':outline_pair(p[2][1],p[3][1]),
       'center_mae':basic(center_errors),'normalized_center_mae':basic(norm_errors),
       'slow_size':[[ink_box(rows[k][2]),ink_box(rows[k][3])] for k in inds]}

def read_original():
    m=json.loads((BLIND/'prediction.json').read_text(encoding='utf8'))
    assert sha(BLIND/'prediction.png')==m['image_sha256'] and sha(BLIND/'glyphs.npz')==m['trace_sha256']
    pred=load_trace(BLIND/'glyphs.npz');assert ''.join(c for c,a,b in pred)==m['text']
    return pred

def print_scores(out):
    print('shape & natural',out['shape']['count'],round(out['shape']['mean'],3),round(out['human_mean_same_position'],3),'center MAE',out['center_mae'])
    print('positions',[(i,TEXT[i],round(q['mean'],2), round(out['human_by_position'][i]['mean'],2)) for i,q in out['shape_by_position'].items()])
    print('pairs',[(i,q['text'],q['prediction']['edge'],[v['edge'] for v in q['values']],q['prediction']['center'],[v['center'] for v in q['values']]) for i,q in out['pairs'].items()])
    print('spans etc',[(k,v['width'],v['height_median'],v['drive_past_span'],v['drive_past_bridge']) for k,v in out['actual'].items()],
          'pred',out['reference']['width'],out['reference']['drive_past_span'],'slow',out['slow_vs_slow'])

if __name__=='__main__':
    cv2.setNumThreads(1);pred=read_original();real=extract()
    out=score(pred,real,list(range(5)))
    (LAB/'blind-results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
    print_scores(out)
