"""Load photo-derived glyphs and recognize exact Unicode labels, including multi-character forms."""
import base64
from io import BytesIO
import json
from pathlib import Path
import regex
from PIL import Image
from ink_samples import ROOT

SAMPLES=ROOT/"symbols"/"old-samples.json"
OPERATOR_DIR=SAMPLES.parent/"operators-study"
EXPRESSION_DIR=SAMPLES.parent/"expressions-study"
DIVISION_DIR=SAMPLES.parent/"division-expression-study"
SET_DIR=SAMPLES.parent/"set-expression-study"
NUMBERED_SET_DIR=SAMPLES.parent/"numbered-sets-study"
PERCENT_STUDY=SAMPLES.parent/"percent-comparison-study"
SUM_STUDY=SAMPLES.parent/"percent-sum-study"
PROB_STUDY=SAMPLES.parent/"probability-percent-study"
REVERSED_PROB_STUDY=SAMPLES.parent/"reversed-probability-study"
SET_TERM=r"(?:\( *)*[A-Z](?: *\))*"
SET_RUN=regex.compile(r"(?<![A-Za-z0-9])"+SET_TERM+r"(?: *[∩∪=] *"+SET_TERM+r")+(?![A-Za-z0-9])")
ARITHMETIC_SIGNS=frozenset("+±=≠×÷")
FORMULA_CHARS=frozenset("0123456789()+±=≠×÷−-./% ")
FORMAT="personal-ink-samples-v1"
BREAKS=frozenset("。，；！？.,;!?\n")


def add_bundle(assets, bundle, replace=False):
    for key,items in bundle["bank"].items():
        if replace:
            assets["bank"][key]=list(items)
            assets["spacing"]["bottom"][key]=list(bundle["bottom"][key])
        else:
            assets["bank"].setdefault(key,[]).extend(items)
            assets["spacing"]["bottom"].setdefault(key,[]).extend(bundle["bottom"][key])
    assets.setdefault("symbolTokens",[]).extend(bundle["bank"])


def add_measured_operators(assets):
    bundle=json.loads((OPERATOR_DIR/"operators.json").read_text(encoding="utf8"))
    # Keep the original long equals from the user's photographed p = p->next; assignment.
    assets["assignmentEquals"]={"bank":assets["bank"]["="],
                                "bottom":assets["spacing"]["bottom"].get("=",[0])}
    add_bundle(assets,bundle,replace=True)
    assets["symbolTokens"]=list(dict.fromkeys(assets["symbolTokens"]))
    assets["operatorRules"]=bundle["rules"]


def formula_gap(left,right,rules):
    if right in rules and (left in tuple("0123456789") or left==")"):
        return rules[right]["left"]
    if left in rules and (right in tuple("0123456789") or right=="("):
        return rules[left]["right"]
    return None


def expression_roles(tokens):
    """Identify arithmetic within mixed text, including the two observed uses of ±."""
    roles=[None]*len(tokens)
    start=0
    for stop in range(len(tokens)+1):
        if stop<len(tokens) and (tokens[stop] in FORMULA_CHARS or regex.fullmatch(r"[0-9]+",tokens[stop])):continue
        run=tokens[start:stop]
        if any(t in ARITHMETIC_SIGNS for t in run) and any(t.isascii() and t.isdigit() for t in run):
            depth=0
            for i in range(start,stop):
                t=tokens[i]
                if t==")":depth=max(0,depth-1)
                roles[i]="±（括号内）" if t=="±" and depth else t
                if t=="(":depth+=1
        start=stop+1
    return roles


def expression_gap(left,right,profile,style):
    if not left or not right or " " in (left,right):return None
    before,after=profile["before"],profile["after"]
    if right in before and (left.isdigit() or left==")"):return before[right][style]
    if left in after and (right.isdigit() or right=="("):return after[left][style]
    return None


def division_positions(roles):
    """Ink-edge intervals measured for a digit divided by a digit or a parenthesized number."""
    positions={}
    opens=[]
    digits=set("0123456789")
    for i,token in enumerate(roles):
        if token is None:
            opens.clear()
        elif token=="÷" and 0<i<len(roles)-1:
            if roles[i-1] in digits and (roles[i+1] in digits or roles[i+1]=="("):
                positions[i]="before_division"
                positions[i+1]="after_division"
        elif token=="(":
            opens.append(i)
        elif token==")" and opens:
            start=opens.pop()
            if positions.get(start)=="after_division":
                if roles[start+1] in digits:positions[start+1]="inside_open"
                if roles[i-1] in digits:positions[i]="inside_close"
    return positions


def set_letter_slot(prev):
    return {None:"start","(":"open","=":"rhs"}.get(prev,"operand")


def add_set_notation(assets,directory=SET_DIR,prefix="set/",name="setNotation"):
    profile=json.loads((directory/"profile.json").read_text(encoding="utf8"))
    formulas=assets["expressions"]
    for key in ("bank","bottom"):
        source=profile[key]
        formulas[key].update({prefix+c:items for c,items in source.items()})
        for alias,indices in profile["slots"].items():
            formulas[key][prefix+alias]=[source[alias[0]][i] for i in indices]
    assets[name]={k:profile[k] for k in ("gaps","slope","span","training_count","marker_gap","rhs_band_gap","rhs_insets") if k in profile}


def add_set_roles(tokens,roles,bank,reversed_sets=False):
    if "∪" not in tokens and "∩" not in tokens:return
    # Keep match indices aligned with existing multi-character tokens.
    source="".join(t if len(t)==1 else "\0" for t in tokens)
    for match in SET_RUN.finditer(source):
        if not any(c in match[0] for c in "∪∩"):continue
        prefix="set/reversed/" if reversed_sets and regex.search(r"∩\([A-Z]∪[A-Z]\)",match[0].replace(" ","")) else "set/"
        prev=None
        for i in range(match.start(),match.end()):
            c=tokens[i];key=prefix+c
            if c.isalpha():
                candidate=key+"."+set_letter_slot(prev)
                if candidate in bank:key=candidate
            roles[i]=key
            if c!=" ":prev=c


def item_markers(tokens):
    """A single conventional space after a list marker is represented by its measured optical gap."""
    compact=[];markers=set();i=0
    while i<len(tokens):
        c=tokens[i];compact.append(c)
        if (len(c)==1 and "①"<=c<="⑳" and (i==0 or tokens[i-1].isspace()) and i+1<len(tokens)):
            space=tokens[i+1]==" "
            nxt=i+1+int(space)
            if nxt<len(tokens) and regex.fullmatch(r"[A-Z]|[0-9]+%?",tokens[nxt]):
                markers.add(len(compact)-1);i+=int(space)
        i+=1
    return compact,markers


def add_percentages(assets):
    profile=json.loads((PERCENT_STUDY/"profile.json").read_text(encoding="utf8"))
    measured=assets["expressions"]
    for key in ("bank","bottom"):
        for label,values in profile[key].items():
            measured[key]["pct/"+label]=values
        measured[key]["pct/%"]=profile[key]["after5"]+profile[key]["after0"]
    for group in profile["joined"]:
        # Keep the pair available to the renderer without making it a text-wide tokenizer entry.
        assets["bank"][group]=profile["bank"][group]
        assets["spacing"]["bottom"][group]=profile["bottom"][group]
    assets["percentage"]={key:profile[key] for key in ("joined","gaps","slope","span","training_count")}


def percent_tokens(tokens,groups,custom):
    compact=[];i=0
    while i<len(tokens):
        if i+2<len(tokens) and tokens[i+2]=="%" and (i==0 or not regex.fullmatch(r"[0-9]+|[.．]",tokens[i-1])):
            a,b=tokens[i:i+2]
            if len(a)==len(b)==1 and a+b in groups and a not in custom and b not in custom:
                compact.append(a+b);i+=2;continue
        compact.append(tokens[i]);i+=1
    return compact


def add_percent_sums(assets):
    profile=json.loads((SUM_STUDY/"profile.json").read_text(encoding="utf8"))
    notation=json.loads((SUM_STUDY/"notations.json").read_text(encoding="utf8"))
    for key in ("bank","bottom"):
        assets["expressions"][key].update({"pct/sum/"+label:values for label,values in profile[key].items()})
        dest=assets["bank"] if key=="bank" else assets["spacing"]["bottom"]
        for label in profile["parts"]:dest[label]=profile[key][label]
        dest.update(notation[key])
    assets["percentSum"]={key:profile[key] for key in ("gaps","slope","span","parts","training_count")}
    assets["probabilityWords"]=[label for label in notation["bank"] if len(label)>1]


def sum_tokens(tokens,amounts,notation,custom):
    out=[];i=0
    while i<len(tokens):
        token=tokens[i];following=tokens[i+1:i+4]
        if token=="P" and len(following)==3 and following[0]=="(" and following[2]==")":
            word=token+"".join(following)
            if word in notation and not custom.intersection((token,*following)):
                out.append(word);i+=4;continue
        if (token+"%" in amounts and following[:1]==["%"] and
            ((i>0 and tokens[i-1] in ("+","=")) or (i+2<len(tokens) and tokens[i+2] in ("+","="))) and
            not custom.intersection((token,"%",*token))):
            out.append(token+"%");i+=2;continue
        out.append(token);i+=1
    return out


def sum_context(tokens,markers,sums,comparison,style):
    roles={};gaps={}
    amounts=sums["parts"]
    for i,token in enumerate(tokens):
        if token=="≤" and 0<i<len(tokens)-1 and (tokens[i-1] in amounts or tokens[i+1] in amounts):
            left=tokens[i-1] in amounts or (i>=2 and tokens[i-1]=="%" and tokens[i-2].isascii() and tokens[i-2].isdigit())
            right=i+1
            while right<len(tokens) and regex.fullmatch(r"[0-9]+",tokens[right]):right+=1
            if left and (tokens[i+1] in amounts or (right>i+1 and right<len(tokens) and tokens[right]=="%")):
                roles[i]="pct/≤"
                gaps[i]=comparison["gaps"]["before_comparison"][style]
                gaps[i+1]=comparison["gaps"]["after_comparison"][style]
        if token not in amounts:continue
        roles[i]="pct/sum/"+token
        if i-1 in markers and tokens[i-1]=="②":
            roles[i-1]="pct/sum/②"
            gap=sums["gaps"]["marker50"] if token=="50%" else comparison["gaps"]["marker"]
            gaps[i]=gap[style]
        if i and tokens[i-1] in ("+","="):
            sign=tokens[i-1];roles[i-1]="pct/sum/"+sign;gaps[i]=sums["gaps"]["after"+sign][style]
        if i+1<len(tokens) and tokens[i+1] in ("+","="):
            sign=tokens[i+1];roles[i+1]="pct/sum/"+sign;gaps[i+1]=sums["gaps"]["before"+sign][style]
    return roles,gaps


def add_probabilities(assets,*,reversed_order=False):
    directory=REVERSED_PROB_STUDY if reversed_order else PROB_STUDY
    prefix="prob/reversed/" if reversed_order else "prob/"
    profile=json.loads((directory/"profile.json").read_text(encoding="utf8"))
    for key in ("bank","bottom"):
        assets["expressions"][key].update({prefix+label:values for label,values in profile[key].items()})
        if not reversed_order:
            dest=assets["bank"] if key=="bank" else assets["spacing"]["bottom"]
            for label in profile["parts"]:dest[label]=profile[key][label]
    name="reversedProbabilityLayout" if reversed_order else "probability"
    assets[name]={k:profile[k] for k in ("gaps","right_offset","parts","training_count")}


def probability_tokens(tokens,profile,words,custom):
    """Retain a touching equals and numeral only inside a photographed P(...) clause."""
    compact=[];i=0
    while i<len(tokens):
        word=tokens[i];compact.append(word)
        if word in words and i+2<len(tokens) and tokens[i+1]=="=":
            amount=tokens[i+2];suffix="="+amount
            if suffix in profile["parts"] and not custom.intersection((word,suffix,amount,amount[:-1],*suffix,*word)):
                compact.append(suffix);i+=3;continue
        i+=1
    return compact


def probability_context(tokens,profile,words,custom,style,alternate=None):
    roles={};gaps={};blanks=set();offsets={};clauses={}
    for i in range(len(tokens)-1):
        word,suffix=tokens[i:i+2]
        if word not in words or suffix not in profile["parts"]:continue
        if custom.intersection((word,suffix,suffix[1:],suffix[1:-1],*word,*suffix)):continue
        clauses[i]=(word,suffix)
    swaps={i for i,clause in clauses.items() if alternate and clause==("P(B)","=25%")
           and clauses.get(i+3)==("P(A)","=50%") and tokens[i+2] in (" ",",","，")}
    for i,(word,suffix) in clauses.items():
        swapped=i in swaps or i-3 in swaps
        source=alternate if swapped else profile
        prefix="prob/reversed/" if swapped else "prob/"
        roles[i]=prefix+word;roles[i+1]=prefix+suffix
        gaps[i+1]=source["gaps"][word][style]
        if i-3 in clauses and tokens[i-1]==" ":
            # Consume precisely one typed space at the measured optical distance.
            # Other whitespace and typed punctuation keep their own layout.
            separator=alternate if i-3 in swaps else profile
            blanks.add(i-1);gaps[i-1]=0;gaps[i]=separator["gaps"]["between"][style]
            offsets[i]=separator["right_offset"][style]
            offsets[i+1]=offsets[i]
    return roles,gaps,blanks,offsets


def percentage_context(tokens,markers,profile,arithmetic,style):
    """Assign photographed percentages, preserving unbroken numeral pairs and explicit spaces."""
    roles={};gaps={};ends=set()
    measured=profile["gaps"]
    for i,token in enumerate(tokens):
        if token!="%" or i==0 or not regex.fullmatch(r"[0-9]+",tokens[i-1]):continue
        start=i-1
        while start and regex.fullmatch(r"[0-9]+",tokens[start-1]):start-=1
        for k in range(start,i):roles[k]="pct/"+tokens[k]
        key="after"+tokens[i-1][-1]
        if key not in measured:key="%"
        roles[i]="pct/"+key;gaps[i]=measured[key][style]
        if start-1 in markers and tokens[start-1]=="②":
            roles[start-1]="pct/②";gaps[start]=measured["marker"][style]
        if start-2 in ends:
            sign=tokens[start-1]
            if sign=="≤":
                roles[start-1]="pct/≤"
                gaps[start-1]=measured["before_comparison"][style];gaps[start]=measured["after_comparison"][style]
            elif sign in arithmetic["before"] and sign in arithmetic["after"]:
                roles[start-1]=sign
                gaps[start-1]=arithmetic["before"][sign][style];gaps[start]=arithmetic["after"][sign][style]
        ends.add(i)
    return roles,gaps


def set_gap_keys(left,right):
    key="".join("L" if len(c)==1 and "A"<=c<="Z" else c for c in (left,right))
    generic=key.replace("∪","⋄").replace("∩","⋄")
    return [key] if generic==key else [key,generic]


def assignment_equals(tokens):
    result=set()
    visible=[(i,t) for i,t in enumerate(tokens) if t not in (" ","\t")]
    for k in range(1,len(visible)-1):
        i,t=visible[k]
        if t=="=" and visible[k-1][1]=="p" and visible[k+1][1]=="p":
            result.add(i)
    return result


def load_personal(path):
    doc=json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if doc.get("format")!=FORMAT or not isinstance(doc.get("samples"),dict):
        raise ValueError("请选择由笔迹采样页导出的字样 JSON。")
    result={"bank":{},"bottom":{}}
    for key,items in doc["samples"].items():
        if not key.strip() or any(c in key for c in "\r\n\t") or not isinstance(items,list) or not items:
            raise ValueError("字样标签或样本列表无效。")
        for item in items:
            if not isinstance(item,dict) or not isinstance(item.get("png"),str) or not isinstance(item.get("bottom"),int):
                raise ValueError("字样文件缺少有效的墨迹或字底信息。")
            source=item["png"];bottom=item["bottom"]
            with Image.open(BytesIO(base64.b64decode(source,validate=True))) as im:
                if im.format!="PNG" or im.width>1066 or im.height>256 or not im.convert("L").getbbox():
                    raise ValueError("字样需要是有墨迹的 PNG 蒙版。")
            if not isinstance(bottom,int) or abs(bottom)>256:raise ValueError("字样基线值无效。")
            result["bank"].setdefault(key,[]).append(source)
            result["bottom"].setdefault(key,[]).append(bottom)
    return result


def extended_tokens(text, joined, specimens):
    text=text.replace("\r\n","\n").replace("\r","\n")
    registered=sorted(set(specimens)|set(joined)|{"next"},key=len,reverse=True)
    clusters=list(regex.finditer(r"\X",text))
    ends={m.start():m.end() for m in clusters};ends[len(text)]=len(text)
    result=[];i=0
    while i<len(text):
        label=next((t for t in registered if text.startswith(t,i) and i+len(t) in ends),None)
        if label is not None:result.append(label);i+=len(label);continue
        if text.startswith("->",i):result.append("→");i+=2;continue
        j=ends[i];unit=text[i:j];i=j
        result.append({"　":" "}.get(unit,unit))
    return result


def baseline_lifts(tokens,contexts):
    lift=0;result=[]
    for i,t in enumerate(tokens):
        if t in BREAKS:lift=0
        if i>=2 and tokens[i-1]=="，":
            key=tokens[i-2][-1]+"，"+t[0]
            lift=contexts.get(key,0)
        result.append(lift)
    return result
