"""Compare a copyist's reference text with a page-by-page transcription of the ink."""
import argparse
from dataclasses import dataclass
from difflib import SequenceMatcher
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile


@dataclass
class Document:
    text: str
    positions: list[dict]
    lines_per_page: list[int]
    digest: str


def read_document(path: Path, *, paginated: bool) -> Document:
    raw = path.read_bytes()
    pieces, positions, lines_per_page = [], [], []
    new_page = True
    for line_number, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        content = line.strip()
        if not content:
            if paginated:
                new_page = True
            continue
        if new_page:
            lines_per_page.append(0)
            new_page = False
        lines_per_page[-1] += 1
        first_column = len(line) - len(line.lstrip()) + 1
        for column in range(first_column, first_column + len(content)):
            if paginated:
                positions.append({"page": len(lines_per_page), "line": lines_per_page[-1], "column": column})
            else:
                positions.append({"line": line_number, "column": column})
        pieces.append(content)
    if not pieces:
        raise ValueError(f"{path.name} 中没有可比对的文字")
    return Document("".join(pieces), positions, lines_per_page, sha256(raw).hexdigest())


def locate(doc: Document, start: int, end: int) -> dict:
    if start < end:
        return {"text": doc.text[start:end], "first": doc.positions[start], "last": doc.positions[end - 1]}
    # A gap is between two characters, which can fall on different lines or pages.
    return {"text": "", "after": doc.positions[start - 1] if start else None,
            "before": doc.positions[start] if start < len(doc.text) else None}


def compare(reference: Document, transcript: Document) -> dict:
    differences = []
    candidates = {}
    matches = 0
    matcher = SequenceMatcher(None, reference.text, transcript.text, autojunk=False)
    for kind, a, b, c, d in matcher.get_opcodes():
        if kind == "equal":
            matches += b - a
            continue
        differences.append({
            "operation": kind,
            "reference": locate(reference, a, b),
            "transcript": locate(transcript, c, d),
            "context_before": transcript.text[max(0, c - 8):c],
            "context_after": transcript.text[d:d + 8],
        })
        if kind == "replace" and b - a == d - c == 1 and transcript.text[c] == "□":
            candidates[c] = reference.text[a]
    unclear = [{"position": transcript.positions[i], "reference_candidate": candidates.get(i)}
               for i, char in enumerate(transcript.text) if char == "□"]
    return {
        "schema": 1,
        "reference_sha256": reference.digest,
        "transcript_sha256": transcript.digest,
        "summary": {
            "pages": len(transcript.lines_per_page), "lines_per_page": transcript.lines_per_page,
            "reference_characters": len(reference.text), "transcript_characters": len(transcript.text),
            "matched_characters": matches, "difference_blocks": len(differences), "unclear_slots": len(unclear),
        },
        "differences": differences,
        "unclear": unclear,
    }


def write_report(path: Path, data: bytes, inputs: tuple[Path, Path]) -> None:
    if any(path.resolve() == p.resolve() or (path.exists() and path.samefile(p)) for p in inputs):
        raise ValueError("报告路径与输入文件重合，请指定单独的报告文件")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as out:
            tmp = Path(out.name)
            out.write(data)
        os.replace(tmp, path)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path, help="original UTF-8 draft")
    parser.add_argument("--transcript", required=True, type=Path,
                        help="UTF-8 transcription, one handwritten line per line, blank lines separate pages")
    parser.add_argument("--output", type=Path, help="JSON report path (default: standard output)")
    args = parser.parse_args()
    try:
        draft = read_document(args.reference, paginated=False)
        ink = read_document(args.transcript, paginated=True)
        data = (json.dumps(compare(draft, ink), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        if args.output is None:
            sys.stdout.buffer.write(data)
        else:
            write_report(args.output, data, (args.reference, args.transcript))
    except (OSError, ValueError) as error:
        parser.exit(1, f"比对失败：{error}\n")


if __name__ == "__main__":
    main()
