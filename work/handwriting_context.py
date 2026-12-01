"""Character and pair context for the five-line trial and ruled book-review pages."""
import json
from math import floor
from ink_samples import ROOT

LAB=ROOT/"round7"

REVIEW_ONE_IDS = ("1-06-14", "1-07-03", "1-08-07", "1-11-11", "1-17-05",
                  "2-02-17", "2-03-28", "2-08-20", "2-15-16")


def use_review_one(profile):
    """Use the measured width and baseline of the single horizontal stroke 一."""
    cells = {c["id"]: c for c in json.loads((LAB/"review-candidates.json").read_text(encoding="utf8"))}
    forms = [cells[key] for key in REVIEW_ONE_IDS]
    if not all(c["c"] == "一" and c["cut"] == 0 and -22 < c["offset"] < -5 for c in forms):
        raise ValueError("书评中用于「一」的亲笔字样未通过核对。")
    profile["review"]["bank"]["一"] = [c["png"] for c in forms]
    profile["review"]["bottom"]["一"] = [c["offset"] for c in forms]


def context(row,i):
    return "".join((row[i-1] if i else "^",row[i],row[i+1] if i+1<len(row) else "$"))


def pair_context(row,i):
    return "".join((row[i-2] if i>1 else "^",row[i-1],row[i],row[i+1] if i+1<len(row) else "$"))


def paper_window(row,i,right_count):
    left="".join(row[max(0,i-2):i]).rsplit("\n",1)[-1]
    right="".join(row[i+1:i+1+right_count]).split("\n",1)[0]
    return left.rjust(2,"^")+row[i]+right.ljust(right_count,"$")


def ruled_form(tokens, index, study):
    """Choose a measured form when the same character neighbor recurs."""
    windows=study.get("windows")
    if windows:
        if "wide" in windows:
            key=windows["wide"].get(paper_window(tokens,index,2))
            if key:return key
        key=windows["center"].get(context(tokens,index))
        if key:return key
        if index+2<len(tokens):
            key=windows["right"].get("".join(tokens[index:index+3]))
            if key:return key
        if index>=2:
            key=windows["left"].get("".join(tokens[index-2:index+1]))
            if key:return key
    left=tokens[index-1]+tokens[index] if index else ""
    right=tokens[index]+tokens[index+1] if index+1<len(tokens) else ""
    if right and tokens[index]==tokens[index+1] and right in study["before"]:
        return study["before"][right]
    return study["after"].get(left) or study["before"].get(right)


def ruled_gap(left,right,study,tokens=None,index=None):
    if "context_gaps" in study and tokens is not None:
        context_key=paper_window(tokens,index,1)
        if context_key in study["context_gaps"]:return study["context_gaps"][context_key]
    if left+right in study["gaps"]:return study["gaps"][left+right]
    pauses=study.get("pauses",{})
    if len(left)==1 and "一"<=left<="鿿" and right in ("，","。"):
        return pauses.get("before"+right)
    if left=="，" and len(right)==1 and "一"<=right<="鿿":
        return pauses.get("after，")
    return None


def advance_gap(rule,previous_width,current_width):
    if "step" not in rule:
        return rule["gap"]
    return max(rule["minimum"],floor(rule["step"]-(previous_width+current_width)/2+.5))


def add_assets(assets,profile):
    layout=profile.get("round7")
    if not layout:return
    review=profile["review"]
    bank=assets["bank"];bottom=assets["spacing"]["bottom"]
    bank["座"]=layout["seat"]["bank"];bottom["座"]=layout["seat"]["bottom"]
    fresh=[]
    for c,variants in review["bank"].items():
        if c not in bank or c in ("数","值"):
            bank[c]=variants
            bottom[c]=review["bottom"][c]
            fresh.append(c)
    assets["supplementalHan"]=["座",*fresh]
    for c,record in profile.get("measured_han",{}).items():
        bank[c]=record["bank"];bottom[c]=record["bottom"]
        if c not in assets["supplementalHan"]:assets["supplementalHan"].append(c)


def add_ruled_samples(profile,patch):
    ruled=profile["ruled_context"]
    ruled["forms"].update(patch["forms"])
    for key in ("before","after","gaps"):
        # Keep older pair defaults when both photographs provide an example.
        for name,value in patch[key].items():ruled[key].setdefault(name,value)
    for key,items in patch["windows"].items():
        dest=ruled["windows"].setdefault(key,{})
        for name,value in items.items():dest.setdefault(name,value)
    local=ruled.setdefault("context_gaps",{})
    for name,value in patch["context_gaps"].items():local.setdefault(name,value)
    profile.setdefault("measured_han",{}).update(patch["measured_han"])
    profile.setdefault("component_targets",{}).update(patch["component_targets"])
    profile.setdefault("component_ref_files",{}).update(patch.get("component_ref_files",{}))


# Older saved generators import the original name.
add_flash_profile=add_ruled_samples


def load_profiles(profile):
    for file,key in (("profile.json","round7"),("review-profile.json","review")):
        profile[key]=json.loads((LAB/file).read_text(encoding="utf8"))


def pair_gaps(tokens,targets,style,review=None,seed=0):
    for i in range(1,len(tokens)):
        pair=tokens[i-1]+tokens[i]
        if review is not None:
            if pair in review["pairs"]:targets[i]=review["pairs"][pair]
            elif len(pair)==2 and all("\u4e00"<=c<="\u9fff" for c in pair):
                values=review["normal"]
                targets[i]=values[(seed+31*i)%len(values)]
        else:
            key=pair_context(tokens,i)
            if key in style["gaps"]:targets[i]=style["gaps"][key]
