"""Measure each line with the same pen that will draw it."""
from bisect import bisect_left
from dataclasses import dataclass
from math import ceil

import cv2
import numpy as np
import regex

import generate_text as writer


OPEN = frozenset("（【《「『“‘〈([{")
CLOSE = frozenset("，。！？、；：）】》」』”’〉…,.!?;:)]}%％")
PEN_START = 28


@dataclass
class Line:
    text: str
    block: int
    first: bool
    marks: list
    bounds: tuple
    scale: float
    left: int


class Manuscript:
    def __init__(self, title, paragraphs, pen, geometry, seed):
        self.blocks = ([(-1, title)] if title else []) + list(enumerate(paragraphs))
        self.pen = pen
        self.seed = seed
        self.width = geometry["uv_width"]
        self.height = geometry["uv_height"]
        self.baseline = geometry["first_base"]
        self.pitch = geometry["pitch"]
        self.capacity = len(geometry["rules"]) - 2
        self.prose = bool(title) or any(len(p) > 65 for p in paragraphs)
        available = set(pen.bank)
        missing = []
        for _, text in self.blocks:
            run = writer.pen_tokens(pen, text)
            for token in writer.missing_labels(run[0], available):
                missing.append(token)
                available.add(token)
        self.inferred = writer.get_missing(missing, seed, pen.profile)
        self.available = available
        # Keep registered multi-character specimens (and the ASCII arrow) intact at line breaks.
        groups = {s for s in (*pen.joined, *pen.assets.get("symbolTokens", [])) if len(s) > 1}
        groups.update(("->", "next", *pen.assets.get("probabilityWords", [])))
        alternatives = [regex.escape(s) for s in sorted(groups, key=lambda s: (-len(s), s))]
        self.unit = regex.compile("|".join([*alternatives, r"[A-Za-z0-9_]+(?:\.[0-9]+)?%?", r"\X"]))

    def measure(self, text, seed):
        run = writer.pen_tokens(self.pen, text)
        # A line boundary can expose a standalone label that was joined in its paragraph.
        missing = writer.missing_labels(run[0], self.available)
        if missing:
            self.inferred.update(writer.get_missing(missing, self.seed, self.pen.profile))
            self.available.update(missing)
        marks = list(writer.place_glyphs(self.pen, run, self.inferred, seed, baseline=0))
        if not marks:
            return [], (PEN_START, 0, PEN_START, 0)
        bounds = (min(x for _, x, y in marks), min(y for _, x, y in marks),
                  max(x + a.shape[1] for a, x, y in marks), max(y + a.shape[0] for a, x, y in marks))
        return marks, bounds

    def lines_for(self, block, text, body_scale):
        ends = [0, *(m.end() for m in self.unit.finditer(text))]
        start = 0
        row = 0
        while start < len(ends) - 1:
            first = start == 0
            indent = round(63 * body_scale) if first and self.prose and block >= 0 and not text[0].isspace() else 0
            scale = min(1.1, body_scale * 1.22) if block == -1 else body_scale
            margin = PEN_START if not self.prose else 20
            room = self.width - 2 * margin - indent
            seed_offset = 311 if block < 0 else block * 4099
            row_seed = (self.seed + seed_offset + row * 17) % 2**32
            cache = {}

            def measured(end):
                if end not in cache:
                    cache[end] = self.measure(text[ends[start]:ends[end]], row_seed)
                return cache[end]

            def fits(end):
                _, (x0, _, x1, _) = measured(end)
                return round((x1 - min(x0, PEN_START)) * scale) <= room

            # Look ahead a line at a time, even when the input is one long paragraph.
            upper = min(start + 44, len(ends) - 1)
            while upper < len(ends) - 1 and fits(upper):
                upper = min(start + 2 * (upper - start), len(ends) - 1)
            lower = start
            while lower < upper:
                middle = (lower + upper + 1) // 2
                if fits(middle):
                    lower = middle
                else:
                    upper = middle - 1
            end = lower
            if end == start:
                # One long identifier may span a line; retain emoji and complete graphemes.
                a, b = ends[start:start+2]
                pieces = [a + m.end() for m in regex.finditer(r"\X", text[a:b])]
                if len(pieces) <= 1:
                    raise ValueError("一个字样超过了整行可用宽度。")
                ends[start+1:start+2] = pieces
                continue
            # Keep a short last sentence together, especially at the top of a new page.
            tail = len(ends) - 1 - end
            if 0 < tail <= 7 and end >= start + 14:
                stop = len(text.rstrip("。！？.!? "))
                sentence = max(text.rfind(c, ends[start], stop) for c in "。！？.!?") + 1
                candidate = bisect_left(ends, sentence)
                if start < candidate < end and len(ends)-1-candidate <= 18:
                    end = candidate
                else:
                    end = max(start+1, len(ends)-1-9)
            while end > start + 1:
                pos = ends[end]
                legal = pos == len(text) or (text[pos] not in CLOSE and text[pos-1] not in OPEN)
                if legal and fits(end):
                    break
                end -= 1
            if not fits(end):
                raise ValueError("字样宽度超过正文栏。")
            marks, bounds = measured(end)
            if not marks:
                # Include leading whitespace in the same row as its first visible character.
                end += 1
                if end >= len(ends) or not fits(end):
                    raise ValueError("行首空白超过了正文栏宽度。")
                marks, bounds = measured(end)
            x0, _, x1, _ = bounds
            left = margin + indent + round(max(0, x0 - PEN_START) * scale)
            if block == -1:
                left = (self.width - round((x1 - x0) * scale)) // 2
            yield Line(text[ends[start]:ends[end]], block, first, marks, bounds, scale, left)
            start = end
            row += 1

    def pages(self, target):
        initial = .85 if self.prose else 1.
        scales = [initial] if not target else [initial, *(s for s in (.92, .88, .82, .78) if s < initial)]
        best = None
        fewest_orphans = None
        for scale in scales:
            rows = [line for block, text in self.blocks for line in self.lines_for(block, text, scale)]
            minimum = ceil(len(rows) / self.capacity)
            if target and minimum > target:
                continue
            candidate = self.split_pages(rows, target or minimum)
            orphans = sum(prev[-1].block == nxt[0].block
                          and (len(prev) == 1 or prev[-2].block != prev[-1].block
                               or len(nxt) == 1 or nxt[1].block != nxt[0].block)
                          for prev, nxt in zip(candidate, candidate[1:]))
            if not orphans or not target:
                return candidate
            if best is None or orphans < fewest_orphans:
                best, fewest_orphans = candidate, orphans
        if best is not None:
            return best
        raise ValueError(f"按可读字号至少需要 {minimum} 页。请增加页数或让技能自动分页。")

    def split_pages(self, rows, count):
        body_rows = sum(line.block >= 0 for line in rows)
        if count > body_rows:
            raise ValueError(f"全文仅排出 {body_rows} 行正文，无法排成 {count} 个有正文的页面。")
        for block, expected in self.blocks:
            if "".join(row.text for row in rows if row.block == block) != expected:
                raise RuntimeError("逐段核对时发现缺字。")
        pages = []
        at = 0
        for left in range(count, 0, -1):
            remaining = len(rows) - at
            lo = max(1, remaining - (left - 1) * self.capacity)
            hi = min(self.capacity, remaining - (left - 1))
            ideal = min(hi, max(lo, round(remaining / left)))
            boundary = [n for n in range(lo, hi + 1)
                        if abs(n - ideal) <= 2 and (at+n == len(rows) or rows[at+n].first)
                        and rows[at+n-1].block >= 0]
            take = min(boundary, key=lambda n: (abs(n-ideal), -n)) if boundary else ideal
            page = rows[at:at+take]
            if not any(r.block >= 0 for r in page):
                raise ValueError("标题占满整页，请缩短标题或增加每页的正文。")
            pages.append(page)
            at += take
        if at != len(rows):
            raise RuntimeError("分页后少了一行正文。")
        return pages

    def draw(self, lines):
        layer = np.zeros((self.height + 1, self.width + 1), np.float32)
        records = []
        for index, row in enumerate(lines):
            x0, y0, x1, y1 = row.bounds
            strip = np.zeros((y1-y0, x1-x0), np.float32)
            for mask, x, y in row.marks:
                h, w = mask.shape
                region = strip[y-y0:y-y0+h, x-x0:x-x0+w]
                np.maximum(region, mask, out=region)
            scale = min(row.scale, (self.pitch-5) / strip.shape[0])
            if scale != 1:
                shape = (max(1, round(strip.shape[1]*scale)), max(1, round(strip.shape[0]*scale)))
                strip = cv2.resize(strip, shape, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC).clip(0, 1)
            base = self.baseline + index * self.pitch
            y = min(max(base + round(y0*scale), base - self.pitch + 13), base + 9 - strip.shape[0])
            x = row.left
            right, bottom = x + strip.shape[1], y + strip.shape[0]
            if not (0 <= x < right <= self.width and 0 <= y < bottom < self.height):
                raise ValueError("有笔画越过纸面边缘。")
            layer[y:bottom, x:right] = strip
            records.append(dict(paragraph=row.block, text=row.text, box=[x, y, right, bottom]))
        return layer, records
