"""Use the first two handwritten repetitions to estimate gaps for new neighbors."""
import json
from math import floor
from statistics import median
from generate_text import current_profile, load_assets
from optical_spacing import RULES
from round2_freeze import sha
from round3_score import ink_box
from round4_extract import extract
from round4_prediction import TEXT
from round4_register import LAB


def fit():
    known = load_assets(current_profile(3))["spacing"]["pairs"]
    edges = []
    for row in extract([0, 1]):
        boxes = [ink_box(entry) for entry in row]
        edges.append([r[0] - l[2] for l, r in zip(boxes, boxes[1:])])
    def estimate(i):
        return floor(median(row[i] for row in edges) + 0.5)
    pairs = {}
    for i, (left, right) in enumerate(zip(TEXT, TEXT[1:])):
        pair = left + right
        if "，" not in pair and pair not in known:
            pairs[pair] = estimate(i)
    comma = TEXT.index("，")
    pauses = {TEXT[comma-1:comma+2]: [estimate(comma-1), estimate(comma)]}
    result = {"training_rows": [1, 2], "blind_sha256": sha(LAB / "blind-results.json"),
              "pairs": pairs, "pauses": pauses}
    RULES.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print(result)


if __name__ == "__main__":
    fit()
