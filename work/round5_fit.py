"""Fit only the repeatable rise after the comma, using the first two new lines."""
from statistics import median
import json
from round5_measure import layout,controls
from round5_extract import extract
from round5_register import LAB
from round2_freeze import sha


if __name__=="__main__":
    target=median(layout(row)["lift"] for row in extract([0,1]))
    existing=layout(controls()["current"])["lift"]
    out={"training_rows":[1,2],"blind_sha256":sha(LAB/"blind-results.json"),
         "clause_lift":{"线，慢":round(target-existing)}}
    (LAB/"layout.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf8")
    print(out)
