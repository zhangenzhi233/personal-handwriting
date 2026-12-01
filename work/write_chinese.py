import hashlib
import json
import sys
from pathlib import Path
import random
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from ink_samples import ROOT, STUDY, FONT, old_style, image_for
sys.path.insert(0,str(Path(__file__).resolve().parent/"model"))
from sdt import SDTGenerator

STYLE_INDICES = [0,1,2,3,4,6,7,10,12,13,14,15,16,17,19,20,21,22,25,26,27,28,30]
TARGET = "指针向前移动，指针回到原位。"
LETTERS = list(dict.fromkeys(c for c in TARGET+"数值" if c not in "，。"))

def sample_view(ink):
    # White is paper in the published model input. Keep each crop's proportions.
    density=np.clip(ink/max(.2,np.percentile(ink[ink>.11],85)),0,1)
    h,w=ink.shape
    s=54/max(h,w)
    ih,iw=max(1,round(h*s)),max(1,round(w*s))
    patch=cv2.resize(density,(iw,ih),interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_CUBIC)
    canvas=np.ones((64,64),np.float32)
    y=(64-ih)//2;x=(64-iw)//2
    canvas[y:y+ih,x:x+iw]=1-np.clip(patch,0,1)
    return canvas

def read_paths(pred):
    seq=np.vstack(([0,0,1,0,0],pred))
    pos=np.cumsum(seq[:,:2],axis=0)
    strokes=[]; current=[]
    for point,state in zip(pos,seq[:,2:]):
        if state[2]==1:
            break
        current.append(point)
        if state[1]==1:
            strokes.append(current)
            current=[]
    if current:
        strokes.append(current)
    pts=np.vstack(strokes)
    low=pts.min(axis=0); high=pts.max(axis=0); wh=high-low
    return {"aspect":round(float(wh[0]/max(wh[1],1e-6)),4),
            "strokes":[np.round((np.array(s)-low)/np.maximum(wh,1e-6),5).tolist() for s in strokes]}

def run():
    bank=old_style()
    folder=ROOT/"model"; model_path=folder/"checkpoint-iter199999.pth"
    with model_path.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    assert digest=="e23ae03af8099c9fa09bc4f1b80dad3f3457cc73e651e4f6e23ff6aa1e41aa89"
    chars=(folder/"chars.txt").read_text(encoding="utf-8")
    db=np.load(folder/"content.npz")["glyphs"]
    torch.manual_seed(1961)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    net=SDTGenerator()
    net.load_state_dict(torch.load(model_path,map_location="cpu",weights_only=True),strict=True)
    net.to(device).eval()
    from probe_styles import thin
    all_inputs=torch.from_numpy(np.stack([1-thin(sample_view(i[2])).astype(np.float32) for i in bank])).to(device)
    target=torch.from_numpy(np.stack([db[chars.index(c)] for c in LETTERS]).astype(np.float32)/255).unsqueeze(1).to(device)
    all_out=[]
    for variant in range(4):
        idx=random.Random(20261129+variant).sample(STYLE_INDICES,15)
        b=all_inputs[idx][None,:,None,:,:].expand(len(LETTERS),-1,-1,-1,-1).contiguous()
        with torch.inference_mode():
            prediction=net.inference(b,target,120).cpu().numpy()
        glyphs={c:read_paths(v) for c,v in zip(LETTERS,prediction)}
        all_out.append({"refs":idx,"glyphs":glyphs})
        print(variant,[len(glyphs[c]["strokes"]) for c in LETTERS],flush=True)
    obj={"target":TARGET,"source_sha256":digest,"style_indices":STYLE_INDICES,
         "style_records":[{"page":bank[i][0],"label":bank[i][1],"rect":bank[i][3]} for i in STYLE_INDICES],
         "device":str(device),"preprocessing":"Zhang-Suen thinning of the style reference only","variants":all_out}
    (STUDY/"chinese-paths.json").write_text(json.dumps(obj,ensure_ascii=False),encoding="utf-8")
    board=Image.new("RGB",(76*len(LETTERS),324),"#fffdf8");d=ImageDraw.Draw(board)
    font=ImageFont.truetype(FONT,17)
    for j,c in enumerate(LETTERS):
        d.text((j*76+25,2),c,font=font,fill="#394748")
        for i,v in enumerate(all_out):
            g=v["glyphs"][c];h=min(53,54/max(.8,g["aspect"]));w=h*g["aspect"]
            for stroke in g["strokes"]:
                pts=[(j*76+round((70-w)/2+x*w),round(31+i*72+(60-h)/2+y*h)) for x,y in stroke]
                if len(pts)>1: d.line(pts,fill="#33302e",width=2,joint="curve")
                else:d.ellipse([pts[0],(pts[0][0]+2,pts[0][1]+2)],fill="#33302e")
    board.save(STUDY/"chinese-qa.png")
if __name__=="__main__":
    run()

