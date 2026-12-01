"""Recreate the sealed renders exactly, or freeze updated predictions before measurement."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from generate_text import one_page, PROFILE, RECENT
from round2_geometry import LAB,FROZEN
from ink_samples import ROOT

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def dump_trace(path,row):
    tokens=[c for c,a,b in row]
    masks={str(i):a for i,(c,a,b) in enumerate(row)}
    np.savez_compressed(path,tokens=np.array(tokens),boxes=np.asarray([b for c,a,b in row]),**masks)

def read_trace(tag,key):
    with np.load(LAB/(tag+'-'+key+'.npz')) as data:
        return [(str(c),data[str(i)].copy(),list(map(int,data['boxes'][i]))) for i,c in enumerate(data['tokens'])]

def freeze(old):
    spec=json.loads((FROZEN/'predictions.json').read_text(encoding='utf8'))
    manifest={'version':'v1' if old else 'v2','source':sha(FROZEN/'predictions.json'),'renders':{}}
    tag='pre' if old else 'post'
    if not old:
        manifest['profile']=sha(PROFILE);manifest['style_refs']=sha(RECENT)
        manifest['new_training']='A1, A2 only; no measured B glyphs'
    for q in spec['predictions']:
        key=q['id'];out=LAB/(tag+'-'+key+'.png');capture=[]
        bankout=LAB/(tag+'-'+key+'-model.json') if key=='B' and not old else None
        one_page(q['text'],q['seed'],out,bankout,use_current=not old,trace=capture,revision=2)
        if old:
            assert sha(FROZEN/q['file'])==q['sha256']
            assert np.array_equal(np.asarray(Image.open(FROZEN/q['file'])),np.asarray(Image.open(out))),key+' regenerated pixels differ from seal'
        tr=LAB/(tag+'-'+key+'.npz');dump_trace(tr,capture)
        manifest['renders'][key]={'seed':q['seed'],'render':sha(out),'trace':sha(tr)}
    (LAB/(tag+'-manifest.json')).write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    print(tag,'verified',list(manifest['renders']),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag',choices=['pre','post'])
    freeze(p.parse_args().tag=='pre')
