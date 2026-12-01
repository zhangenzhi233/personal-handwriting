"""Score the two pre-receipt renders at the same five real lines and twelve Han positions."""
from itertools import combinations
import json
import cv2
import numpy as np
from experiment import outline_pair
from round2_freeze import sha
from round3_score import ink_box, load_trace, basic, bridge
from round4_extract import extract
from round4_register import LAB, FROZEN, seal_check
from round4_prediction import TEXT

COMMA=TEXT.index('，')
HAN=[i for i,c in enumerate(TEXT) if c!='，']
PAIRS=range(len(TEXT)-1)
GROUPS={'过了':(2,3),'慢慢':(7,8),'驶向':(9,10)}

def layout(row):
    assert ''.join(c for c,a,b in row)==TEXT
    b=[ink_box(q) for q in row]
    c=np.asarray([(a[0]+a[2])/2 for a in b])
    h=float(np.median([b[i][3]-b[i][1] for i in HAN]))
    width=max(x[2] for x in b)-min(x[0] for x in b)
    depth=[x[3] for x in b]
    return {'boxes':b,'height':h,'width':width,'width_h':width/h,
            'left_minus_right_bottom':float(np.median(depth[:COMMA])-np.median(depth[COMMA+1:])),
            'clause_gap':b[COMMA+1][0]-b[COMMA-1][2],
            'center':np.diff(c).tolist(),'center_h':(np.diff(c)/h).tolist(),
            'edge':[b[i+1][0]-b[i][2] for i in PAIRS],
            'group_width':{k:max(b[i][2],b[j][2])-min(b[i][0],b[j][0]) for k,(i,j) in GROUPS.items()},
            'connected':{k:bridge([row[i],row[j]])['0.2'] for k,(i,j) in GROUPS.items()},
            'slow_shape':outline_pair(row[7][1],row[8][1])}

def compare(pred,real):
    p=layout(pred);r=[layout(row) for row in real]
    shapes=np.array([[outline_pair(pred[i][1],row[i][1]) for i in HAN] for row in real])
    def errors(key):
        return abs(np.asarray([g[key] for g in r])-np.array(p[key]))
    center=errors('center');norm=errors('center_h');edge=errors('edge')
    return {'layout':p,'glyph_count':int(shapes.size),'interval_count':int(center.size),
            'mean_shape':float(shapes.mean()),'center_mae':float(center.mean()),'center_h_mae':float(norm.mean()),
            'edge_mae':float(edge.mean()),'width_mae':float(errors('width').mean()),
            'width_h_mae':float(errors('width_h').mean()),'per_row_shape':shapes.mean(axis=1).tolist(),
            'per_row_centers':center.mean(axis=1).tolist(),'per_shape':dict(zip(HAN,shapes.mean(axis=0).tolist())),
            'per_center_error':center.mean(axis=0).tolist(),'per_edge_error':edge.mean(axis=0).tolist()}

def human(real):
    layouts=[layout(r) for r in real]
    combos=list(combinations(range(len(real)),2))
    shapes=np.asarray([[outline_pair(real[i][k][1],real[j][k][1]) for k in HAN] for i,j in combos])
    cen=np.asarray([r['center'] for r in layouts])
    pitches=np.asarray([np.abs(cen[i]-cen[j]) for i,j in combos])
    return {'rows':layouts,'natural_shape':float(shapes.mean()),'natural_centers':float(pitches.mean()),
            'natural_shape_by_pos':dict(zip(HAN,shapes.mean(axis=0).tolist())),
            'natural_position_center_mae':pitches.mean(axis=0).tolist(),
            'width_range':basic([g['width'] for g in layouts]),'height_range':basic([g['height'] for g in layouts])}

def get_controls():
    spec=seal_check()
    out={key:load_trace(FROZEN/d['trace']) for key,d in spec['controls'].items()}
    for key,row in out.items():
        meta=spec['controls'][key];p=layout(row)
        assert p['width']==meta['width'] and p['boxes']==meta['glyph_ink_boxes']
        assert p['edge']==meta['signed_edge_gaps'] and p['center']==meta['center_pitches']
    return out

def run():
    cv2.setNumThreads(1);real=extract();control=get_controls()
    scored={k:compare(v,real) for k,v in control.items()};facts=human(real)
    record={'manifest_sha256':sha(FROZEN/'predictions.json'),'extraction_sha256':sha(LAB.parent/'round4_extract.py'),
            'eligible':'All 12 Han positions and all 12 adjacent pairs in each of the five lines. All commas separately legible. Each of the two 慢 retains its position. Touching marks divided at their visible stroke boundary.',
            'controls':scored,'observed':facts}
    (LAB/'blind-results.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf8')
    obs=facts['rows']
    print('actual widths', [r['width'] for r in obs], 'heights',[r['height'] for r in obs],
          'lift',[r['left_minus_right_bottom'] for r in obs],'natural',facts['natural_shape'],facts['natural_centers'])
    print('slow actual',[round(r['slow_shape'],2) for r in obs])
    for k,s in scored.items():
        print(k,{key:round(s[key],3) for key in ('mean_shape','center_mae','center_h_mae','edge_mae','width_mae')},
              'width',s['layout']['width'],'lift',s['layout']['left_minus_right_bottom'],'slow',round(s['layout']['slow_shape'],2))
        print('shapes',[(TEXT[i],round(s['per_shape'][i],2)) for i in HAN])
    for i in PAIRS:
        print(i,TEXT[i:i+2],'edge',scored['prior']['layout']['edge'][i],scored['current']['layout']['edge'][i],[r['edge'][i] for r in obs],
              'center',scored['prior']['layout']['center'][i],scored['current']['layout']['center'][i],[r['center'][i] for r in obs])
if __name__=='__main__':run()
