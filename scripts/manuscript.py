"""Render an inline text or UTF-8 file using the installed personal handwriting project."""
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import uuid



def read_body(request):
    title = (request.get("title") or "").strip()
    if "\n" in title or "\r" in title:
        raise ValueError("标题请写在一行内。")
    if "file" in request:
        text = Path(request["file"]).read_text(encoding="utf-8-sig")
    else:
        text = request["text"]
    lines = [line for line in text.splitlines() if line.strip()]
    if title and lines and lines[0].strip() == title:
        lines.pop(0)
    if not lines:
        raise ValueError("正文是空的，请提供要写的文字。")
    return title, lines


def pdf_runtime():
    override = os.environ.get("PERSONAL_INK_PDF_PYTHON")
    if override:
        return override
    if all(importlib.util.find_spec(k) for k in ("reportlab", "pypdf")):
        return sys.executable
    raise RuntimeError("请用 PERSONAL_INK_PDF_PYTHON 指向含 Pillow、reportlab、pypdf 的 Python。")


def preview(paths, target):
    from PIL import Image

    thumbs = []
    for path in paths[:2]:
        with Image.open(path) as image:
            thumb = image.convert("RGB")
        thumb.thumbnail((730, 980), Image.Resampling.LANCZOS)
        thumbs.append(thumb)
    sheet = Image.new("RGB", (sum(p.width for p in thumbs) + 14, max(p.height for p in thumbs)), "#e5e4e1")
    sheet.paste(thumbs[0], (0, 0))
    sheet.paste(thumbs[1], (thumbs[0].width+14, 0))
    sheet.save(target, quality=91)


def generate(request):
    repo = Path(__file__).resolve().parents[1]
    root = Path(request.get("project") or os.environ.get("PERSONAL_INK_PROJECT") or repo).expanduser().resolve()
    required = ("work/study/browser-bank.json", "work/round7/blank-geometry.json", "work/round13/profile.json")
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise ValueError("渲染需要本地个人笔迹数据。用 -ProjectRoot 或 PERSONAL_INK_PROJECT 指向含 work 的数据目录。"
                         "缺少 " + "、".join(missing) + "。公开样张见 docs/index.html，复算可运行 python tools/verify_showcase.py。")
    os.environ["PERSONAL_INK_PROJECT"] = str(root)
    sys.path.insert(0, str(repo / "work"))
    import regex
    from PIL import Image
    import generate_text as writer
    from ink_layout import Manuscript
    from handwriting_context import LAB, use_review_one
    from capture_paper import SHOTS, choose_captures, render_in_capture

    title, paragraphs = read_body(request)
    seed = request.get("seed", secrets.randbits(32))
    if not 0 <= seed < 2**32:
        raise ValueError("种子可取 0 至 4294967295。")
    target = request.get("pages")
    if target is not None and target < 1:
        raise ValueError("指定页数应为正整数。")
    fixed = request.get("photos") or []
    if any(s not in SHOTS for s in fixed):
        raise ValueError("可用的照片名称为 " + "、".join(SHOTS))
    if fixed and target and len(fixed) != target:
        raise ValueError("指定的照片数量应与页数相同。")
    runtime = pdf_runtime()
    profile = writer.current_profile(23)
    use_review_one(profile)
    pen = writer.prepare_pen(profile, "ruled", request.get("samples"))
    geometry = json.loads((LAB/"blank-geometry.json").read_text(encoding="utf-8"))
    manuscript = Manuscript(title, paragraphs, pen, geometry, seed)
    pages = manuscript.pages(target or len(fixed) or None)
    shots = fixed or choose_captures(max(len(pages), len(SHOTS)), seed)
    default_output = Path.cwd() / "手写稿"
    folder = Path(request.get("output") or default_output).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8])
    body = "\n".join(paragraphs)
    manifest = dict(title=title, profile_revision=23, seed=seed,
                    body_han=len(regex.findall(r"\p{Unified_Ideograph}", body)),
                    body_sha256=hashlib.sha256(body.encode()).hexdigest(),
                    inferred_labels=list(manuscript.inferred), pages=[])
    with tempfile.TemporaryDirectory(dir=folder, prefix=".ink-") as staging:
        stage = Path(staging) / "ready"
        stage.mkdir()
        names = []
        used = set()
        last_shot = None
        for index, lines in enumerate(pages):
            layer, records = manuscript.draw(lines)
            if len(used) == len(SHOTS):
                used.clear()
            choices = [shots[index]] if fixed else list(dict.fromkeys([shots[index], *shots, *SHOTS]))
            for shot in choices:
                if not fixed and (shot in used or shot == last_shot):
                    continue
                try:
                    page, camera = render_in_capture(layer, shot)
                    break
                except ValueError as error:
                    if fixed or "切到正文" not in str(error):
                        raise
            else:
                raise ValueError("当前取景容不下本页的全部笔画。")
            used.add(shot)
            last_shot = shot
            name = f"page-{index+1:02}.png"
            page.save(stage/name, "PNG")
            with Image.open(stage/name) as saved:
                saved.verify()
            manifest["pages"].append(dict(image=name, shot=shot, ink_bounds=camera["ink_bounds"], rows=records))
            names.append(name)
        subprocess.run([runtime, "-B", "-X", "utf8", str(Path(__file__).with_name("export_pdf.py")), str(stage)],
                       check=True)
        if len(names) > 1:
            preview([stage/name for name in names], stage/"preview.jpg")
        (stage/"layout.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        # Publish only after every page and the lossless PDF have been checked.
        stage.rename(final)
    result = dict(ok=True, pages=len(names), body_han=manifest["body_han"], seed=seed,
                  inferred_types=len(manifest["inferred_labels"]), photos=[p["shot"] for p in manifest["pages"]],
                  images=[str(final/name) for name in names], pdf=str(final/"manuscript.pdf"),
                  layout=str(final/"layout.json"))
    if len(names) > 1:
        result["preview"] = str(final/"preview.jpg")
    return result


if __name__ == "__main__":
    try:
        result = generate(json.load(sys.stdin))
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(json.dumps(dict(ok=False, error=str(error)), ensure_ascii=False), file=sys.stderr)
        sys.exit(1)
    print(json.dumps(result, ensure_ascii=False))
