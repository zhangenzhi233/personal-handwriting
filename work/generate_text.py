"""本机试写：已采字用个人字样，其他收录汉字由 SDT 根据旧稿风格即时生成。"""
import argparse
import base64
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image
from ink_samples import ROOT, STUDY, OLD
from paper_render import projected_ink, render, OUT
from chinese_trial import model_ink
from handwriting_context import LAB as REVIEW_LAB, add_assets as add_chinese_assets, add_ruled_samples, advance_gap, context as han_context, load_profiles, pair_gaps, paper_window, ruled_form, ruled_gap
from optical_spacing import RULES, ink_sides, read_rules, target_gaps
from extended_ink import (SAMPLES,OPERATOR_DIR,EXPRESSION_DIR,DIVISION_DIR,SET_DIR,NUMBERED_SET_DIR,PERCENT_STUDY,add_bundle,add_measured_operators,add_set_notation,add_percentages,
                          add_set_roles,assignment_equals,baseline_lifts,division_positions,extended_tokens,expression_roles,
                          expression_gap,formula_gap,item_markers,load_personal,percent_tokens,percentage_context,set_gap_keys,
                          SUM_STUDY,add_percent_sums,sum_tokens,sum_context,
                          PROB_STUDY,REVERSED_PROB_STUDY,add_probabilities,probability_tokens,probability_context)

PUNCT="。！？、：；.?!:"
PROFILE=ROOT/"round2"/"profile.json"
RECENT=ROOT/"round2"/"recent-refs.npz"
ROUND3_PROFILE=ROOT/"round3"/"profile.json"
HAN_STUDY=ROOT/"round6"

def load_assets(profile=None):
    assets=json.loads((STUDY/"browser-bank.json").read_text(encoding="utf8"))
    if profile is None:return assets
    for ch,items in profile["bank"].items():
        assets["bank"].setdefault(ch,[]).extend(items)
    gaps=assets["spacing"]
    for key in ("pairs","bottom","opening"):
        for token,items in profile["spacing"].get(key,{}).items():
            gaps.setdefault(key,{}).setdefault(token,[]).extend(items)
    for key in ("normal","comma","aftercomma"):
        gaps[key].extend(profile["spacing"][key])
    if profile.get("extended") and SAMPLES.exists():
        add_bundle(assets,json.loads(SAMPLES.read_text(encoding="utf8")))
        constructed=SAMPLES.with_name("constructed.json")
        if constructed.exists():add_bundle(assets,json.loads(constructed.read_text(encoding="utf8")))
        if profile.get("measured_operators"):
            add_measured_operators(assets)
        if profile.get("contextual_math"):
            assets["expressions"]=json.loads((EXPRESSION_DIR/"profile.json").read_text(encoding="utf8"))
        if profile.get("division_spacing"):
            assets["divisionSpacing"]=json.loads((DIVISION_DIR/"spacing.json").read_text(encoding="utf8"))["gaps"]
        if profile.get("set_notation"):add_set_notation(assets)
        if profile.get("numbered_sets"):
            add_set_notation(assets,NUMBERED_SET_DIR,"set/reversed/","reversedSet")
            markers=NUMBERED_SET_DIR/"markers.json"
            if markers.is_file():
                add_bundle(assets,json.loads(markers.read_text(encoding="utf8")),replace=True)
        if profile.get("percentages"):add_percentages(assets)
        if profile.get("percent_sums"):add_percent_sums(assets)
        if profile.get("probability"):add_probabilities(assets)
        if profile.get("reversed_probability"):add_probabilities(assets,reversed_order=True)
    add_chinese_assets(assets,profile)
    return assets

def current_profile(revision=None):
    if not PROFILE.exists():return None
    pre=json.loads(PROFILE.read_text(encoding="utf8"))
    if revision==2 or not ROUND3_PROFILE.exists():return pre
    extra=json.loads(ROUND3_PROFILE.read_text(encoding="utf8"))
    for c,items in extra["bank"].items():
        pre["bank"].setdefault(c,[]).extend(items)
    for key in ("pairs","bottom","opening"):
        for c,items in extra["spacing"][key].items():
            pre["spacing"].setdefault(key,{}).setdefault(c,[]).extend(items)
    for key in ("normal","comma","aftercomma"):
        pre["spacing"][key].extend(extra["spacing"][key])
    pre["joined"]=extra["joined"]
    pre["vary_repeats"]=extra["vary_repeats"]
    if revision != 3 and RULES.exists():
        pre["optical_spacing"] = read_rules()
    if revision is None or revision>=5:
        path=ROOT/"round5"/"layout.json"
        if path.exists():
            pre["clause_lift"]=json.loads(path.read_text(encoding="utf8"))["clause_lift"]
        pre["extended"]=True
    if (revision is None or revision>=6) and (OPERATOR_DIR/"operators.json").is_file():
        pre["measured_operators"]=True
    if (revision is None or revision>=7) and (EXPRESSION_DIR/"profile.json").is_file():
        pre["contextual_math"]=True
    if (revision is None or revision>=8) and (DIVISION_DIR/"spacing.json").is_file():
        pre["division_spacing"]=True
    if (revision is None or revision>=9) and (SET_DIR/"profile.json").is_file():
        pre["set_notation"]=True
    if (revision is None or revision>=10) and (NUMBERED_SET_DIR/"profile.json").is_file():
        pre["numbered_sets"]=True
    if (revision is None or revision>=11) and (PERCENT_STUDY/"profile.json").is_file():
        pre["percentages"]=True
    if (revision is None or revision>=12) and (SUM_STUDY/"profile.json").is_file() and (SUM_STUDY/"notations.json").is_file():
        pre["percent_sums"]=True
    if (revision is None or revision>=13) and (PROB_STUDY/"profile.json").is_file():
        pre["probability"]=True
    if (revision is None or revision>=14) and (REVERSED_PROB_STUDY/"profile.json").is_file():
        pre["reversed_probability"]=True
    if (revision is None or revision>=15) and (HAN_STUDY/"profile.json").is_file():
        new_han=json.loads((HAN_STUDY/"profile.json").read_text(encoding="utf8"))
        pre["bank"].update(new_han["bank"])
        pre["spacing"]["bottom"].update(new_han["bottom"])
        pre["han_calibration"]={k:new_han[k] for k in ("chars","styles")}
    if (revision is None or revision>=16) and (REVIEW_LAB/"review-profile.json").is_file():
        load_profiles(pre)
    ruled_path=ROOT/"round8"/"profile.json"
    if (revision is None or revision>=17) and ruled_path.is_file():
        pre["ruled_context"]=json.loads(ruled_path.read_text(encoding="utf8"))
    additional=ROOT/"round9"/"profile.json"
    if (revision is None or revision>=18) and additional.is_file() and "ruled_context" in pre:
        patch=json.loads(additional.read_text(encoding="utf8"))
        ruled=pre["ruled_context"]
        for key in ("forms","after","before","gaps"):ruled[key].update(patch[key])
        ruled["windows"]=patch["windows"];ruled["pauses"]=patch["pauses"]
        pre["ruled_reference_pairs"]=True
    flash_path=ROOT/"round10"/"profile.json"
    if (revision is None or revision>=19) and flash_path.is_file() and "ruled_context" in pre:
        add_ruled_samples(pre,json.loads(flash_path.read_text(encoding="utf8")))
    fixes_path=ROOT/"round10"/"review-fixes.json"
    if (revision is None or revision>=20) and fixes_path.is_file() and "review" in pre:
        fixes=json.loads(fixes_path.read_text(encoding="utf8"))["cells"]
        book=pre["review"];replaced={f["replaces"] for f in fixes.values()}
        book["sources"]=[s for s in book["sources"] if s["id"] not in replaced]
        for c,f in fixes.items():
            book["sources"].append(f["source"]);book["bank"][c]=[f["png"]];book["bottom"][c]=[f["bottom"]]
        pre["review_fixes"]=fixes
    question_path=ROOT/"round11"/"profile.json"
    if (revision is None or revision>=21) and question_path.is_file() and "ruled_context" in pre:
        add_ruled_samples(pre,json.loads(question_path.read_text(encoding="utf8")))
    time_path=ROOT/"round12"/"profile.json"
    if (revision is None or revision>=22) and time_path.is_file() and "ruled_context" in pre:
        add_ruled_samples(pre,json.loads(time_path.read_text(encoding="utf8")))
    reading_path=ROOT/"round13"/"profile.json"
    if (revision is None or revision>=23) and reading_path.is_file() and "ruled_context" in pre:
        patch=json.loads(reading_path.read_text(encoding="utf8"))
        add_ruled_samples(pre,patch)
        pre["ruled_context"]["advances"]=patch["advances"]
    return pre

def tokenize(text,joined=()):
    left=text.replace("\r\n","\n").replace("\r","\n").replace("，",",")
    result=[];i=0
    while i<len(left):
        if left.startswith("next",i):result.append("next");i+=4
        elif left.startswith("->",i):result.append("→");i+=2
        elif left[i:i+2] in joined:result.append(left[i:i+2]);i+=2
        else:
            c=left[i]
            result.append({"，":"，",",":"，","　":" ","\t":"  ","；":";"}.get(c,c));i+=1
    return result

def get_missing(missing,seed,profile=None):
    if not missing:return {}
    folder=ROOT/"model";chars=(folder/"chars.txt").read_text(encoding="utf8")
    unavailable=[c for c in missing if len(c)!=1 or c not in chars]
    if unavailable:raise ValueError("这些字形需要亲笔样本："+ " ".join(unavailable)+"。可在试写页从照片采集，再用 --samples 载入导出的字样库。")
    import torch
    from write_chinese import SDTGenerator,read_paths
    bank=np.load(STUDY/"style-input.npz")["refs"]
    recent=np.load(RECENT)["refs"] if profile is not None else None
    if profile and "han_calibration" in profile:
        with np.load(HAN_STUDY/"recent-refs.npz") as extra:
            recent=np.concatenate((recent,extra["refs"]))
    if profile and "round7" in profile:
        for file in ("seat-refs.npz","review-refs.npz"):
            with np.load(REVIEW_LAB/file) as extra:
                recent=np.concatenate((recent,extra["refs"]))
    if profile and profile.get("ruled_reference_pairs"):
        with np.load(ROOT/"round9"/"style-refs.npz") as extra:
            recent=np.concatenate((recent,extra["refs"]))
    contents=np.load(folder/"content.npz")["glyphs"]
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu");torch.set_num_threads(4)
    model=SDTGenerator()
    model.load_state_dict(torch.load(folder/"checkpoint-iter199999.pth",weights_only=True,map_location="cpu"),strict=True)
    model.to(device).eval()
    rng=np.random.default_rng(seed);out={c:[] for c in missing}
    related=profile.get("component_targets",{}) if profile else {}
    shared_styles={}
    for exemplar in {related[c] for c in missing if c in related}:
        ref_path=profile.get("component_ref_files",{}).get(exemplar,"round10/component-refs.npz")
        with np.load(ROOT/ref_path) as extra:
            shared_styles[exemplar]=torch.from_numpy(extra[exemplar]).to(device)
    for variant in range(2):
        if recent is None:
            selected=bank[rng.choice(len(bank),size=15,replace=False)]
        else:
            # Take one of the two specimens for each selected letter.
            ids=rng.choice(recent.shape[0],size=7,replace=False)
            samples=recent[ids,rng.integers(recent.shape[1],size=len(ids))]
            selected=np.concatenate([bank[rng.choice(len(bank),size=8,replace=False)],samples])
        refs=torch.from_numpy(selected).to(device)
        for j in range(0,len(missing),24):
            group=missing[j:j+24]
            content=torch.from_numpy(np.stack([contents[chars.index(c)] for c in group]).astype(np.float32)/255).unsqueeze(1).to(device)
            styles=refs[None,:,None,:,:].expand(len(group),-1,-1,-1,-1).contiguous()
            if any(c in related for c in group):
                # expand(...).contiguous() can share refs' storage for a single
                # target. Keep the ordinary style pool intact for other targets.
                styles=styles.clone()
                for k,c in enumerate(group):
                    if c in related:styles[k,-1,0]=shared_styles[related[c]][variant]
            with torch.inference_mode():
                seq=model.inference(styles,content,120).cpu().numpy()
            for ch,s in zip(group,seq):
                desc=read_paths(s)
                a=model_ink(desc,int(rng.integers(34,40)))
                if profile is not None:
                    from experiment import bound_mask
                    l,t,r,b=bound_mask(a)
                    a=a[max(0,t-1):b+1,max(0,l-1):r+1]
                    h,w=a.shape
                    height=profile["scale"]["height"]
                    width=height*profile["scale"]["aspect"]
                    a=cv2.resize(a,(max(3,round(w*width)),max(3,round(h*height))),interpolation=cv2.INTER_AREA if max(width,height)<=1 else cv2.INTER_CUBIC).clip(0,1)
                out[ch].append(a)
    return out

def punctuation(c):
    a=np.zeros((20,14),np.float32)
    if c=="。":cv2.circle(a,(7,15),3,.60,1,cv2.LINE_AA)
    elif c==".":cv2.circle(a,(6,16),1,.60,-1,cv2.LINE_AA)
    elif c=="、":cv2.line(a,(5,14),(8,17),.58,2,cv2.LINE_AA)
    elif c=="；":a[5:7,7:9]=.60;cv2.line(a,(8,13),(5,18),.58,2,cv2.LINE_AA)
    elif c in ":：":a[5:7,5:7]=.58;a[15:17,5:7]=.58
    elif c in "!！":cv2.line(a,(8,1),(6,13),.65,2);a[17:19,5:7]=.64
    else:
        cv2.ellipse(a,(7,5),(4,4),0,180,365,.64,2)
        cv2.line(a,(11,6),(6,13),.64,2);a[17:19,5:7]=.60
    return a

@dataclass
class Pen:
    profile: dict
    assets: dict
    joined: dict
    custom_keys: set
    book: dict
    bank: dict
    code_masks: list
    contextual: dict
    handwriting_roles: dict
    context_images: dict
    calibration_trial: bool


def decode_masks(items):
    return [np.asarray(Image.open(BytesIO(base64.b64decode(item))).convert("L"), np.float32)/255
            for item in items]


def prepare_pen(profile, paper_name, sample_file=None, *, calibration_trial=False):
    """Load and decode the personal specimens once for a complete manuscript."""
    assets = load_assets(profile)
    joined = profile.get("joined", {}) if profile else {}
    space=assets["spacing"]
    book=profile.get("review") if profile and paper_name=="ruled" else None
    ruled=profile.get("ruled_context") if book else None
    if book:
        assets["bank"].update(book["bank"])
        space["bottom"].update(book["bottom"])
    custom_keys=set()
    if sample_file:
        user_bundle=load_personal(sample_file)
        add_bundle(assets,user_bundle,replace=True)
        custom_keys=set(user_bundle["bank"])
        joined={k:v for k,v in joined.items() if k not in custom_keys}
    bank = {key: decode_masks(items) for key, items in assets["bank"].items()}
    codes = decode_masks(assets.get("assignmentEquals", {}).get("bank", []))
    expressions = {key: decode_masks(items) for key, items in assets.get("expressions", {}).get("bank", {}).items()}
    newer = profile.get("round7", {}) if profile else {}
    roles = newer.get("contexts", {}) if calibration_trial and not book else {}
    if ruled:
        roles = ruled["forms"]
    forms = {key: decode_masks(value["bank"]) for key, value in roles.items()}
    return Pen(profile, assets, joined, custom_keys, book, bank, codes, expressions, roles, forms, calibration_trial)


def pen_tokens(pen, text):
    assets, custom_keys = pen.assets, pen.custom_keys
    joined = dict(pen.joined)
    extended = bool(pen.profile and pen.profile.get("extended"))
    tokens=extended_tokens(text,joined,assets.get("symbolTokens",[])) if extended else tokenize(text,joined)
    percentages=assets.get("percentage",{})
    if percentages:tokens=percent_tokens(tokens,percentages["joined"],custom_keys)
    sums=assets.get("percentSum",{})
    if sums:
        tokens=sum_tokens(tokens,sums["parts"],assets["probabilityWords"],custom_keys)
        joined={**joined,**{k:v for k,v in sums["parts"].items() if k not in custom_keys}}
    probability=assets.get("probability",{})
    if probability:
        tokens=probability_tokens(tokens,probability,assets["probabilityWords"],custom_keys)
        joined.update({k:v for k,v in probability["parts"].items() if k not in custom_keys})
    reversed_set=assets.get("reversedSet",{})
    tokens,markers=item_markers(tokens) if reversed_set else (tokens,set())
    return tokens, joined, markers


def missing_labels(tokens, bank):
    return list(dict.fromkeys(t for t in tokens if t not in bank and not t.isspace() and not (len(t)==1 and t in PUNCT)))


def place_glyphs(pen, run, inferred, seed, *, baseline=64, pitch=64, right_edge=None, trace=None):
    """Yield the original masks and their pen positions. An open right edge measures a line before wrapping."""
    tokens, joined, markers = run
    profile, assets, book = pen.profile, pen.assets, pen.book
    space, custom_keys = assets["spacing"], pen.custom_keys
    bank = {**pen.bank, **inferred} if inferred else pen.bank
    extended = bool(profile and profile.get("extended"))
    ruled = profile.get("ruled_context") if book else None
    percentages, sums = assets.get("percentage", {}), assets.get("percentSum", {})
    probability = assets.get("probability", {})
    reversed_probability, reversed_set = assets.get("reversedProbabilityLayout"), assets.get("reversedSet", {})
    rng = np.random.default_rng(seed)
    x,base,prev=28,baseline,"";pcount=0;last_pick=None;prev_started_line=False
    rules=profile.get("optical_spacing") if profile else None
    lifts_by_context=profile.get("clause_lift",{}) if extended else {}
    han=profile.get("han_calibration",{}) if profile else {}
    if han:
        style=han["styles"][seed%len(han["styles"])]
        rules={k:{**rules[k],**style[k]} for k in ("pairs","pauses")}
        lifts_by_context={**lifts_by_context,**style["clause_lift"]}
    targets=target_gaps(tokens,rules)
    newer=profile.get("round7",{}) if profile else {}
    if newer and (pen.calibration_trial or book):
        new_style=newer["styles"][seed%len(newer["styles"])]
        pair_gaps(tokens,targets,new_style,book,seed)
        lifts_by_context={} if book else {**lifts_by_context,**new_style["lift"]}
    advances={}
    if ruled:
        for i in range(1,len(tokens)):
            if custom_keys.intersection(tokens[i-1:i+1]):continue
            gap=ruled_gap(tokens[i-1],tokens[i],ruled,tokens,i)
            if gap is not None:targets[i]=gap
            rule=ruled.get("advances",{}).get(paper_window(tokens,i,1))
            if rule:
                advances[i]=rule
                targets[i]=rule["gap"]
    math_rules=assets.get("operatorRules",{})
    assignments=assignment_equals(tokens) if math_rules and "=" not in custom_keys else set()
    code=assets.get("assignmentEquals",{})
    code_masks=pen.code_masks
    written=assets.get("expressions",{})
    contextual=pen.contextual
    roles=expression_roles(tokens) if written else [None]*len(tokens)
    sets=assets.get("setNotation",{})
    if sets:add_set_roles(tokens,roles,contextual,bool(reversed_set))
    for i in markers:roles[i]="set/reversed/"+tokens[i]
    for i in range(1,len(tokens)):
        gap=formula_gap(tokens[i-1],tokens[i],math_rules)
        if roles[i-1] and roles[i]:
            measured=expression_gap(roles[i-1],roles[i],written,seed%3)
            if measured is not None:gap=measured
            if roles[i-1].startswith("set/") and roles[i].startswith("set/"):
                local=reversed_set if roles[i].startswith("set/reversed/") else sets
                for key in set_gap_keys(tokens[i-1],tokens[i]):
                    if key in local["gaps"]:
                        gap=local["gaps"][key][seed%3]
                        break
        if i-1 in markers:gap=reversed_set["marker_gap"][seed%3]
        if gap is not None:targets[i]=gap
    if "divisionSpacing" in assets:
        for i,edge in division_positions(roles).items():
            targets[i]=assets["divisionSpacing"][edge][seed%3]
    if percentages:
        percent_roles,percent_gaps=percentage_context(tokens,markers,percentages,written,seed%3)
        if sums:
            sum_roles,sum_gaps=sum_context(tokens,markers,sums,percentages,seed%3)
            percent_roles.update(sum_roles);percent_gaps.update(sum_gaps)
        for i,value in percent_roles.items():roles[i]=value
        for i,value in percent_gaps.items():targets[i]=value
    blank_separators=set();prob_offsets={}
    if probability:
        prob_roles,prob_gaps,blank_separators,prob_offsets=probability_context(tokens,probability,assets["probabilityWords"],custom_keys,seed%3,reversed_probability)
        for i,value in prob_roles.items():roles[i]=value
        for i,value in prob_gaps.items():targets[i]=value
    lifts=baseline_lifts(tokens,lifts_by_context) if extended else [0]*len(tokens)
    previous_ink_right = None
    previous_ink_width = None
    expression_origin=None
    suppress_lift=False
    percent_picks={};han_picks={}
    personal_han=(set(han.get("chars",()))|set(assets.get("supplementalHan",()))) - custom_keys
    if book:personal_han|=set(book["bank"])-custom_keys
    track_repeats=personal_han | (set(inferred) if profile and profile.get("ruled_reference_pairs") else set())
    handwriting_roles, context_images = pen.handwriting_roles, pen.context_images
    for i, ch in enumerate(tokens):
        if i in blank_separators:continue
        role=roles[i]
        is_set=bool(role and role.startswith("set/"))
        is_percent=bool(role and role.startswith("pct/"))
        previous_role=roles[i-1] or "" if i else ""
        if role is None or i in markers or i-1 in markers or (i and (is_set!=previous_role.startswith("set/") or is_percent!=previous_role.startswith("pct/"))):expression_origin=None
        if ch=="\n":
            x=28;base+=pitch;prev="";pcount=0;last_pick=None;prev_started_line=False
            percent_picks.clear();han_picks.clear();continue
        if extended and ch=="\t":
            x=28+((x-28)//80+1)*80;prev=" ";last_pick=None;continue
        if ch.isspace():x+=8*len(ch);prev=" ";last_pick=None;continue
        starts_line=not prev
        first=ch[0] if ch in joined else ch
        if ch=="p" and not ({"p","p2"} & custom_keys):key="p" if pcount%2==0 else "p2";pcount+=1
        else:key=ch
        from_expression=role in contextual and ch not in custom_keys and i not in assignments
        hand_key=han_context(tokens,i) if ch not in custom_keys else ""
        if ruled and ch not in custom_keys:
            hand_key=ruled_form(tokens,i,ruled)
        variant_key=("math",role) if from_expression else key
        if ruled and hand_key in context_images:
            variant_key=("ruled",hand_key)
        repeat_key=variant_key if ruled else ch
        if key in bank:
            if from_expression:imgs=contextual[role]
            elif hand_key in context_images:imgs=context_images[hand_key]
            elif i in assignments:imgs=code_masks
            else:imgs=bank[key]
            prior=percent_picks.get(role) if is_percent and from_expression else None
            if ch in track_repeats:prior=han_picks.get(repeat_key)
            if prior is None and last_pick and last_pick[0]==variant_key:prior=last_pick[1]
            if profile and profile.get("vary_repeats") and prior is not None and len(imgs)>1:
                choice=int(rng.integers(len(imgs)-1))
                choice+=choice>=prior
            else:choice=int(rng.integers(len(imgs)))
            a=imgs[choice];last_pick=(variant_key,choice)
            if is_percent and from_expression:percent_picks[role]=choice
            if ch in track_repeats:han_picks[repeat_key]=choice
        elif key in PUNCT:a=punctuation(key);last_pick=None
        else:raise ValueError(f"字库暂不支持 {key}")
        next_uses_ink = i + 1 < len(targets) and targets[i + 1] is not None
        if targets[i] is not None or next_uses_ink:
            ink_left, ink_right = ink_sides(a)
        if prev and prev!=" ":
            pair=prev+first
            at_opening=prev_started_line and pair in space.get("opening",{})
            if at_opening:gaps=space["opening"][pair]
            elif pair in space["pairs"]:gaps=space["pairs"][pair]
            elif prev=="，":gaps=space["aftercomma"]
            elif ch=="，":gaps=space["comma"]
            elif ch in "0123456789":gaps=[7,9,11,13]
            else:gaps=space["normal"]
            sampled=round(float(rng.choice(gaps)))
            # Calibrated neighbors can interleave without their pen marks touching.
            x+=sampled if at_opening or (profile is not None and pair in profile["spacing"]["pairs"]) else max(0,sampled)
            if targets[i] is not None and not (prev_started_line and prev == "，"):
                gap=targets[i]
                if i in advances:
                    gap=advance_gap(advances[i],previous_ink_width,ink_right-ink_left)
                if from_expression and role=="set/reversed/B.rhs" and prev=="=" and tokens[i-1]=="=":
                    gap=reversed_set["rhs_band_gap"][seed%3]-reversed_set["rhs_insets"][choice]
                x = previous_ink_right + gap - ink_left
        if not lifts[i]:suppress_lift=False
        if right_edge is not None and x+a.shape[1]>right_edge:
            x=28;base+=pitch;starts_line=True;suppress_lift=True
            expression_origin=None
            if probability and role and role.startswith("prob/"):
                prob_offsets.pop(i,None)
                if ch in assets["probabilityWords"]:prob_offsets.pop(i+1,None)
            if x+a.shape[1]>right_edge:raise ValueError("这个字样宽于纸面正文区，请缩小或分组采集。")
        if from_expression:off=written["bottom"][role][choice]
        elif hand_key in handwriting_roles:off=handwriting_roles[hand_key]["bottom"][choice]
        elif i in assignments:off=rng.choice(code["bottom"])
        elif ch in personal_han or ((ch in math_rules or ch in assets.get("probabilityWords",()) or (sums and ch=="P")) and ch not in custom_keys):off=space["bottom"][ch][choice]
        else:off=rng.choice(space["bottom"].get(ch,[0]))
        if role and role.startswith("prob/"):
            off+=prob_offsets.get(i,0)
        elif role and i not in markers:
            center=x+a.shape[1]/2
            if expression_origin is None:expression_origin=center
            layout=percentages if is_percent else reversed_set if role.startswith("set/reversed/") else sets if is_set else written
            if role.startswith("pct/sum/"):layout=sums
            off+=layout["slope"]*min(center-expression_origin,layout["span"])
        y=base-a.shape[0]+round(off)-(0 if suppress_lift else lifts[i])
        yield a, int(x), int(y)
        if trace is not None:
            if ch in joined:
                parts=reversed_probability["parts"][ch] if from_expression and role.startswith("prob/reversed/") else joined[ch]
                for part in parts[choice]:
                    ax=x+part["x"];ay=y+part["y"]
                    m=np.asarray(Image.open(BytesIO(base64.b64decode(part["png"]))),np.float32)/255
                    trace.append((part["c"],m,[int(ax),int(ay),int(ax+m.shape[1]),int(ay+m.shape[0])]))
            else:trace.append((ch,a,[int(x),int(y),int(x+a.shape[1]),int(y+a.shape[0])]))
        previous_ink_right = x + ink_right if next_uses_ink else None
        previous_ink_width = ink_right-ink_left if next_uses_ink else None
        x+=a.shape[1];prev=ch[-1] if ch in joined else ch;prev_started_line=starts_line


def one_page(text,seed,out=None,export_missing=None,*,use_current=True,trace=None,revision=None,sample_file=None,paper_name="original",calibration_trial=False,capture=None):
    if capture is not None:
        if paper_name!="ruled":raise ValueError("实拍视角需要使用蓝色横线信纸。")
        from capture_paper import SHOTS, choose_captures, render_in_capture
        if capture=="auto":capture=choose_captures(1,seed)[0]
        if capture not in SHOTS:raise ValueError("未知的实拍视角 "+str(capture))
    if paper_name=="operators":
        g=json.loads((OPERATOR_DIR/"paper.json").read_text(encoding="utf8"))
        paper_file=OLD/"operators-paper.jpg"
    elif paper_name=="original":
        g=json.loads((STUDY/"scene.json").read_text(encoding="utf8"))["geometry"]
        paper_file=STUDY/"paper-input.jpg"
    elif paper_name=="ruled":
        g=json.loads((REVIEW_LAB/"blank-geometry.json").read_text(encoding="utf8"))
        paper_file=OLD/"review-blank.jpg"
    else:raise ValueError("未知的信纸照片。")
    profile = current_profile(revision) if use_current else None
    pen = prepare_pen(profile, paper_name, sample_file, calibration_trial=calibration_trial)
    run = pen_tokens(pen, text)
    if not any(t.strip() for t in run[0]):raise ValueError("请输入要试写的文字。")
    needs = missing_labels(run[0], pen.bank)
    inferred = get_missing(needs, seed, profile)
    if export_missing:
        from paper_render import mask_data
        Path(export_missing).write_text(json.dumps({k:[mask_data(a) for a in v] for k,v in inferred.items()},ensure_ascii=False),encoding="utf8")
    plane = np.zeros((g["uv_height"]+1, g["uv_width"]+1), np.float32)
    for a,x,y in place_glyphs(pen, run, inferred, seed, baseline=g.get("first_base",70),
                              pitch=g.get("pitch",64), right_edge=plane.shape[1]-18, trace=trace):
        if y<0 or y+a.shape[0]>=plane.shape[0]-20:raise ValueError("文字超过一页，请拆成两份试写。")
        region=plane[y:y+a.shape[0],x:x+a.shape[1]];np.maximum(region,a,out=region)
    if capture is None:
        paper=Image.open(paper_file).convert("RGB")
        result=render(paper,projected_ink(plane,g),g)
    else:
        result,_=render_in_capture(plane,capture)
        print("使用实拍视角",capture)
    if out:
        dest=Path(out).resolve();result.save(dest,format="PNG")
    else:
        stamp=datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        dest=OUT/("中文试写-"+stamp+".png")
        with dest.open("xb") as fp:result.save(fp,format="PNG")
    print("已生成",dest)
    if needs:print("使用 SDT 新推断的字", "".join(needs))
    return dest

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    content=ap.add_mutually_exclusive_group()
    content.add_argument("--text")
    content.add_argument("--text-file",type=Path,help="读取 UTF-8 文本，保留算式中的换行。")
    ap.add_argument("--out");ap.add_argument("--seed",type=int);ap.add_argument("--export-missing")
    ap.add_argument("--samples",help="从采样页导出的个人字样 JSON。")
    ap.add_argument("--paper",choices=["original","operators","ruled"],help="original 与 operators 为两张无格信纸，ruled 为书评同款蓝色横线纸。")
    ap.add_argument("--photo",help="使用蓝线信纸的实拍视角，可填 auto、review-blank、review-page1 至 review-page3 或 round8-writing 至 round13-writing。")
    arg=ap.parse_args()
    seed=arg.seed if arg.seed is not None else int(np.random.SeedSequence().entropy)%2**32
    try:
        if arg.text_file is not None:words=arg.text_file.read_text(encoding="utf-8-sig").rstrip("\r\n")
        elif arg.text is not None:words=arg.text
        else:
            print("输入想试写的内容，按回车生成一页。多行算式可以用 --text-file 指定 UTF-8 文本。")
            words=input("> ").strip()
        paper=arg.paper or ("ruled" if arg.photo else "original")
        one_page(words,seed,arg.out,arg.export_missing,sample_file=arg.samples,paper_name=paper,capture=arg.photo)
    except (ValueError,OSError,RuntimeError) as e:
        print("试写未完成。"+str(e));sys.exit(1)

