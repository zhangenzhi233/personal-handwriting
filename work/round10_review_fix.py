"""Correct two book-review labels inspected in their complete original lines."""
import numpy as np

from experiment import bound_mask
from paper_render import mask_data
from round10_study import LAB, OLD, PITCH, ROOT, curved_seam, read, save_json, sha, trim_cell


def fix_book():
    source=ROOT/"round7/page2-ink.npz"
    alpha=np.load(source)["alpha"]
    book=read(ROOT/"round7/review-profile.json")
    cells={}
    # The second-page line 11 has a full 几 before 句. On line 18 the
    # right hook of 几 meets 乎, so do not use that occurrence.
    for c,n,left,right,old_id in (("几",11,412,447,"2-18-14"),("近",18,401,439,"2-18-12")):
        old=[v for v in book["sources"] if v["c"]==c]
        assert len(old)==1 and old[0]["id"]==old_id
        top=n*PITCH-51;strip=alpha[top:n*PITCH+10]
        yy=np.arange(len(strip));x=np.arange(left-3,right+4)
        l,r=[curved_seam(strip.T,np.full(len(strip),v),3) for v in (left,right)]
        shared=sum(int((np.minimum(strip[yy,b-1],strip[yy,b])>.28).sum()) for b in (l,r))
        part=strip[:,x]*((x[None,:]>=l[:,None])&(x[None,:]<r[:,None]))
        mask,(x0,y0,x1,y1)=trim_cell(part)
        a,b,d,e=bound_mask(mask);sx=left-3+x0;sy=top+y0
        loc=dict(c=c,id=f"r10-book2-{n}-{c}",page=2,line=n,box=[sx+a,sy+b,sx+d,sy+e],cut=shared)
        cells[c]=dict(replaces=old_id,png=mask_data(mask),bottom=top+y1-n*PITCH,source=loc)
    save_json(LAB/"review-fixes.json",dict(photo=sha(OLD/"review-page2.jpg"),alpha=sha(source),cells=cells),keep=True)


if __name__=="__main__":fix_book()
