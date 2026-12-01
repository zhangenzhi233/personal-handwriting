"""Place adjacent masks using the horizontal extent of their dark ink."""
import json
from ink_samples import ROOT
from experiment import bound_mask

RULES = ROOT / "round4" / "spacing.json"


def read_rules():
    return json.loads(RULES.read_text(encoding="utf8"))


def target_gaps(tokens, rules):
    gaps = [None] * len(tokens)
    if not rules:
        return gaps
    for i in range(1, len(tokens)):
        left, right = tokens[i - 1][-1], tokens[i][0]
        gaps[i] = rules["pairs"].get(left + right)
    for i in range(1, len(tokens) - 1):
        if tokens[i] == "，":
            context = tokens[i - 1][-1] + "，" + tokens[i + 1][0]
            if context in rules["pauses"]:
                gaps[i:i + 2] = rules["pauses"][context]
    return gaps


def ink_sides(mask):
    left, _, right, _ = bound_mask(mask)
    return left, right
