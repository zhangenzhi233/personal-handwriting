from write_chinese import *

def thin(a):
    m=(a < .68).astype(np.uint8)
    for _ in range(24):
        changes=0
        for k in range(2):
            pad=np.pad(m,1)
            p=[pad[:-2,1:-1],pad[:-2,2:],pad[1:-1,2:],pad[2:,2:],pad[2:,1:-1],pad[2:,:-2],pad[1:-1,:-2],pad[:-2,:-2]]
            n=sum(p);trans=sum(((p[i]==0)&(p[(i+1)%8]==1)).astype(np.uint8) for i in range(8))
            cond=(m>0)&(n>=2)&(n<=6)&(trans==1)
            if k==0:
                cond&=(p[0]*p[2]*p[4]==0)&(p[2]*p[4]*p[6]==0)
            else:
                cond&=(p[0]*p[2]*p[6]==0)&(p[0]*p[4]*p[6]==0)
            changes+=np.sum(cond);m[cond]=0
        if changes==0:break
    return m

def probe():
    bank=old_style();src=ROOT/"model";q=torch.device("cuda");torch.set_num_threads(4)
    net=SDTGenerator().to(q)
    net.load_state_dict(torch.load(src/"checkpoint-iter199999.pth",weights_only=True,map_location="cpu"));net.eval()
    chars=(src/"chars.txt").read_text(encoding="utf8");glyphs=np.load(src/"content.npz")["glyphs"]
    subset=random.Random(20261129).sample(STYLE_INDICES,15)
    inp=np.stack([sample_view(bank[i][2]) for i in subset])
    lines=np.stack([thin(a) for a in inp])
    content=torch.from_numpy(np.stack([glyphs[chars.index(ch)] for ch in LETTERS]).astype(np.float32)/255).unsqueeze(1).cuda()
    modes={"thinned":1-lines.astype(np.float32),"thinned2":1-np.stack([cv2.GaussianBlur(cv2.dilate(a,np.ones((2,2),np.uint8)).astype(np.float32),(3,3),.45) for a in lines]),
           "control":np.stack([glyphs[chars.index(bank[i][1])] for i in subset]).astype(np.float32)/255}
    out={}
    for key,style in modes.items():
        with torch.inference_mode():
            seq=net.inference(torch.from_numpy(style).to(q)[None,:,None,:,:].expand(len(LETTERS),-1,-1,-1,-1).contiguous(),content,120).cpu().numpy()
        out[key]={c:read_paths(v) for c,v in zip(LETTERS,seq)}
        print(key,[len(v["strokes"]) for v in out[key].values()],flush=True)
    (STUDY/"probe.json").write_text(json.dumps(out,ensure_ascii=False),encoding="utf8")
if __name__=="__main__":probe()

