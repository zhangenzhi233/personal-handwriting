import json
import numpy as np
from PIL import Image
from ink_samples import STUDY
from generate_text import one_page
from paper_render import OUT,projected_ink,render
from round3_register import LAB
from round3_prediction import TEXT,SEED
from round3_extract import extract
from round3_score import read_original,score,print_scores
from round2_freeze import dump_trace,sha

OUTPUT=OUT/'第三轮校准后试写.png'

def main():
    blind_hash=sha(LAB/'blind-results.json')
    rows=extract();previous=read_original()
    after=[];one_page(TEXT,SEED,OUTPUT,trace=after,revision=3)
    assert ''.join(c for c,a,b in after)==TEXT and not np.array_equal(after[2][1],after[3][1])
    dump_trace(LAB/'calibrated-glyphs.npz',after)
    g=json.loads((STUDY/'scene.json').read_text(encoding='utf8'))['geometry']
    plane=np.zeros((g['uv_height']+1,g['uv_width']+1),np.float32)
    for _,a,(x,y,r,b) in after:
        region=plane[y:b,x:r];np.maximum(region,a,out=region)
    photo=Image.open(STUDY/'paper-input.jpg').convert('RGB')
    mapped=projected_ink(plane,g)
    img=np.asarray(Image.open(OUTPUT).convert('RGB'))
    assert np.array_equal(img,np.asarray(render(photo,mapped,g)))
    assert not np.any(np.any(img!=np.asarray(photo),axis=2)&(mapped==0))
    pre=score(previous,rows,[2,3,4]);post=score(after,rows,[2,3,4])
    results={'training_rows':[1,2],'blind_sha256':blind_hash,'new_image_sha256':sha(OUTPUT),
             'profile_sha256':sha(LAB/'profile.json'),'before':pre,'after':post}
    assert sha(LAB/'blind-results.json')==blind_hash
    (LAB/'adapted-results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
    for key,res in [('before',pre),('after',post)]:
        print(key,'shape',res['shape']['mean'],'center MAE',res['center_mae']['mean'],
              'width',res['reference']['width'],'slow shape delta',res['prediction_slow_vs_slow'],
              'pair width',res['reference']['drive_past_span'],'bridge',res['reference']['drive_past_bridge'])
        print(key,'spacing',[(i,res['pairs'][i]['prediction']['edge'],res['pairs'][i]['prediction']['center']) for i in [0,2,4,7,8]])

if __name__=='__main__':main()
