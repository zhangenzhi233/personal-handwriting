"""Recompute the published holdout metrics and verify the flat demonstration assets."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "data"
ASSETS = ROOT / "docs" / "assets"
METHODS = {"before": "动笔前预测", "forms": "只换字形", "spacing": "只调字距", "after": "同时校准"}


def read_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_copy_example():
    snippet = ROOT / "examples" / "copy-source"
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / "compare_copy.py"),
                             "--reference", str(snippet / "draft.txt"), "--transcript", str(snippet / "transcript.txt")],
                            check=True, stdout=subprocess.PIPE)
    report = json.loads(result.stdout)
    additions = [d["transcript"] for d in report["differences"] if d["operation"] == "insert"]
    check(any(s["text"] == "书评" and s["first"] == {"page": 1, "line": 1, "column": 15}
              and s["last"]["column"] == 16 for s in additions), "副标题的增写位置与示例不符")
    check(report["summary"]["lines_per_page"] == [2], "书评节选的行数不符")
    return report["summary"]


def verify():
    digests = read_json("asset-sha256.json")
    check(set(digests) == {p.name for p in ASSETS.iterdir() if p.is_file()}, "样张目录与清单不一致")
    for name, expected in digests.items():
        actual = hashlib.sha256((ASSETS / name).read_bytes()).hexdigest()
        check(actual == expected, f"{name} 的 SHA-256 与发布记录不同")

    trial = read_json("round13.json")
    held = [row for row in trial["observations"] if row["role"] == "holdout"]
    check([row["repetition"] for row in held] == [3, 4, 5], "留出遍次与实验记录不同")
    pairs_per_row = len(trial["sentence"]) - 1
    metrics = {}
    for key in METHODS:
        prediction = trial["predictions"][key]
        expected_gaps = prediction["gaps_px"]
        check(len(expected_gaps) == pairs_per_row, f"{key} 的间距数量不对")
        widths = []
        gaps = []
        for row in held:
            widths.append(abs(row["width_px"] - prediction["width_px"]))
            check(len(row["gaps_px"]) == pairs_per_row, "实写间距数量不对")
            for observed, expected in zip(row["gaps_px"], expected_gaps):
                if observed is not None:
                    gaps.append(abs(observed - expected))
        check(len(gaps) == trial["held_gap_count"], "可测字距数与原实验不符")
        width_mae, gap_mae = mean(widths), mean(gaps)
        check(abs(width_mae - prediction["width_mae_px"]) < 1e-9, f"{key} 行宽误差不符")
        check(abs(gap_mae - prediction["gap_mae_px"]) < 1e-9, f"{key} 字距误差不符")
        metrics[key] = {"width_px": prediction["width_px"], "width_mae_px": width_mae,
                        "gap_mae_px": round(gap_mae, 4)}

    results = read_json("results.json")
    essay = results["essay"]
    lines = [line for line in (ASSETS / "essay.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    check(lines[0] == essay["title"], "正文标题不同")
    body = "\n".join(lines[1:])
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    check(digest == essay["body_sha256"] and len(lines[1:]) == essay["paragraphs"], "散文与排版底稿不同")
    # All Han characters used by this particular essay lie in the basic CJK block.
    count = sum(0x4E00 <= ord(ch) <= 0x9FFF for ch in body)
    check(count == essay["body_han"] == sum(p["body_han"] for p in essay["pages"]), "正文汉字数不符")
    check(digests["next-line.png"] == results["pending"]["preview_sha256"], "下轮预测与封存摘要不同")
    return {"verified_assets": len(digests), "body_han": count, "held_rows": len(held),
            "held_gaps": trial["held_gap_count"], "metrics": metrics, "copy_example": verify_copy_example(),
            "gallery": str(ROOT / "docs" / "index.html"), "preview": str(ASSETS / "preview.jpg"),
            "images": [str(ASSETS / page["file"]) for page in essay["pages"]],
            "pdf": str(ASSETS / "manuscript.pdf")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit metrics and local paths as UTF-8 JSON")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        results = verify()
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"校验失败：{error}\n")
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return
    print(f"通过 {results['verified_assets']} 个样张文件校验，正文 {results['body_han']} 字。")
    print("书评节选的两行转录已核对，副标题增写的“书评”定位到第 15、16 列。")
    print(f"独立检验用 {results['held_rows']} 遍亲笔、{results['held_gaps']} 处可测间距。")
    print("方案　　　预测行宽　行宽平均绝对误差　字距平均绝对误差（纸面像素）")
    for key, values in results["metrics"].items():
        print(f"{METHODS[key]}　{values['width_px']:>5}　　　 {values['width_mae_px']:>5.2f}"
              f"　　　　　　 {values['gap_mae_px']:.2f}")


if __name__ == "__main__":
    main()
