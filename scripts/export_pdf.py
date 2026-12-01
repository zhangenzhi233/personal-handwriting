"""Lossless A4 export, verified against the actual page pixels."""
from pathlib import Path
import sys

from PIL import Image
from pypdf import PdfReader
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas


def export(folder):
    paths = sorted(folder.glob("page-*.png"), key=lambda p: int(p.stem.split("-")[-1]))
    target = folder / "manuscript.pdf"
    canvas = Canvas(str(target), pagesize=A4, invariant=1)
    canvas.setTitle("个人笔迹手写稿")
    canvas.setSubject("根据个人字样与实拍信纸生成的笔迹样张")
    page_w, page_h = A4
    for path in paths:
        with Image.open(path) as image:
            w, h = image.size
        fit = min((page_w - 26) / w, (page_h - 26) / h)
        canvas.drawImage(str(path), (page_w-w*fit)/2, (page_h-h*fit)/2, w*fit, h*fit)
        canvas.showPage()
    canvas.save()
    pdf = PdfReader(target)
    if len(paths) != len(pdf.pages):
        raise ValueError("PDF 页数与手写页面不一致。")
    for path, page in zip(paths, pdf.pages):
        objects = [item.get_object() for item in page["/Resources"]["/XObject"].values()]
        with Image.open(path) as image:
            if len(objects) != 1 or objects[0].get_data() != image.convert("RGB").tobytes():
                raise ValueError("PDF 内嵌图像与原始页面不一致。")


if __name__ == "__main__":
    export(Path(sys.argv[1]))
