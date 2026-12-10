"""Read text from screen pixels with Tesseract OCR for the computer tool."""

from __future__ import annotations

import os
import subprocess
from unicodedata import normalize

from .computer_errors import ComputerError


def label_key(text):
    """Compare labels independently of word breaks inserted or missed by OCR."""
    return "".join(normalize("NFKC", text).casefold().split())


def ocr_lines(full):
    """Recognize text lines in screen pixels; each line is a list of (word, left, top, width, height)."""
    import io
    from concurrent.futures import ThreadPoolExecutor

    # Parallel overlapping strips keep recognition near a second on a large screen.
    strips = max(1, min(os.cpu_count() or 1, 12, full.height // 120))
    overlap = 36

    def recognize(index):
        top = max(0, index * full.height // strips - overlap)
        bottom = min(full.height, (index + 1) * full.height // strips + overlap)
        buffer = io.BytesIO()
        full.crop((0, top, full.width, bottom)).save(buffer, format="PNG")
        try:
            done = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "11", "tsv"],
                                  input=buffer.getvalue(), capture_output=True, timeout=40,
                                  env={**os.environ, "OMP_THREAD_LIMIT": "1"})
        except FileNotFoundError as error:
            raise ComputerError("text recognition needs tesseract-ocr installed") from error
        except subprocess.TimeoutExpired as error:
            raise ComputerError("text recognition timed out") from error
        if done.returncode:
            raise ComputerError("text recognition failed: " + done.stderr.decode(errors="replace")[:200])
        return index, top, done.stdout.decode(errors="replace")

    with ThreadPoolExecutor(max_workers=strips) as pool:
        outputs = list(pool.map(recognize, range(strips)))
    lines = {}
    for index, offset, output in outputs:
        for row in output.splitlines()[1:]:
            fields = row.split("\t")
            if len(fields) != 12 or not fields[11].strip() or float(fields[10]) < 30:
                continue
            left, top, width, height = map(int, fields[6:10])
            lines.setdefault((index, *fields[1:5]), []).append((fields[11].strip(), left, top + offset, width, height))
    for words in lines.values():
        words.sort(key=lambda word: word[1])
    return list(lines.values())

def visible_text(desktop, full, limit_chars=3000, *, priority=None):
    """Summarize on-screen text as 'x,y: text', starting with the focused window when visible."""
    rows, seen = [], set()
    for words in ocr_lines(full):
        text = " ".join(word[0] for word in words)
        left = min(word[1] for word in words)
        middle = sum(word[2] + word[4] / 2 for word in words) / len(words)
        x, y = desktop.to_model((left, middle))
        key = (text.casefold(), x // 8, y // 8)
        if sum(character.isalnum() for character in text) < 3 or key in seen:
            continue
        seen.add(key)
        foreground = priority and priority[0] <= left < priority[2] and priority[1] <= middle < priority[3]
        rows.append((not foreground, y, x, text))
    rows.sort()
    summary, used = [], 0
    for _, y, x, text in rows:
        line = f"{x},{y}: {text}"
        if used + len(line) > limit_chars:
            summary.append("[more text on screen; use find_text or zoom with grid]")
            break
        summary.append(line)
        used += len(line) + 1
    return summary

def find_text(desktop, query, limit=12, *, full=None, region=None):
    """Locate visible text in screen pixels with Tesseract OCR."""
    wanted = " ".join(query.lower().split())
    compact = label_key(wanted)
    if not compact:
        raise ComputerError("find_text needs text")
    if full is None:
        full = desktop.capture_full()
    matches = _match_ocr(desktop, wanted, compact, _region_lines(full, region))
    if len(matches) == 1 and matches[0].get("approximate"):
        # The first pass locates a candidate. Read those pixels again at higher resolution before
        # treating the candidate as an exact label. A fuzzy string alone never authorizes a click.
        confirmed = _confirm_candidate(desktop, full, region, matches[0], wanted, compact)
        if confirmed is not None:
            matches = [confirmed]
    return matches[:limit], len(matches)


def _region_lines(full, region, zoom=1):
    if region is None:
        return ocr_lines(full)
    left, top, _, _ = region
    crop = full.crop(region)
    if zoom > 1:
        from PIL import Image

        crop = crop.resize((crop.width * zoom, crop.height * zoom), Image.Resampling.BICUBIC)
    return [[(word, left + x / zoom, top + y / zoom, width / zoom, height / zoom)
             for word, x, y, width, height in line] for line in ocr_lines(crop)]


def _confirm_candidate(desktop, full, scope, candidate, wanted, compact):
    left, top, right, bottom = (round(value / desktop.scale) for value in candidate["box"])
    pad = max(8, bottom - top)
    min_x, min_y, max_x, max_y = scope or (0, 0, full.width, full.height)
    region = (max(min_x, left - 4 * pad), max(min_y, top - pad),
              min(max_x, right + 4 * pad), min(max_y, bottom + pad))
    try:
        lines = _region_lines(full, region, zoom=2)
    except ComputerError:
        return None
    matches = _match_ocr(desktop, wanted, compact, lines, approximate=False)
    if len(matches) == 1 and label_key(matches[0]["text"]) == compact:
        hit = matches[0]
        x1, y1, x2, y2 = candidate["box"]
        if x1 <= hit["x"] <= x2 and y1 <= hit["y"] <= y2:
            return hit
    return None


def _match_ocr(desktop, wanted, compact, lines, *, approximate=True):
    size = len(wanted.split())
    matches = []
    for words in lines:
        for start in range(len(words)):
            for count in range(1, min(size + 2, len(words) - start) + 1):
                span = words[start:start + count]
                if compact in label_key(" ".join(word[0] for word in span)):
                    # Trim surrounding OCR tokens so the click lands on the matched label.
                    while len(span) > 1 and compact in label_key(" ".join(word[0] for word in span[1:])):
                        span = span[1:]
                    while len(span) > 1 and compact in label_key(" ".join(word[0] for word in span[:-1])):
                        span = span[:-1]
                    left = min(w[1] for w in span); top = min(w[2] for w in span)
                    right = max(w[1] + w[3] for w in span); bottom = max(w[2] + w[4] for w in span)
                    x, y = desktop.to_model(((left + right) / 2, (top + bottom) / 2))
                    matches.append({"text": " ".join(word[0] for word in span), "x": x, "y": y,
                                    "box": [*desktop.to_model((left, top)), *desktop.to_model((right, bottom))]})
                    break
            else:
                continue
            break
    if approximate:
        exact = list(matches)
        matches.extend(close for close in close_matches(desktop, lines, wanted)
                       if not any(abs(close["x"] - hit["x"]) < 12 and abs(close["y"] - hit["y"]) < 12 for hit in exact))
    unique = {}
    for match in matches:
        unique.setdefault((label_key(match["text"]), match["x"] // 6, match["y"] // 6), match)
    return sorted(unique.values(), key=lambda match: (match["y"], match["x"]))

def close_matches(desktop, lines, wanted):
    """Tolerate OCR misreadings such as 'Pagg 3' when no exact match exists."""
    from difflib import SequenceMatcher

    size, found = len(wanted.split()), []
    digits = [c for c in wanted if c.isdigit()]
    for words in lines:
        for start in range(max(1, len(words) - size + 1)):
            span = words[start:start + size]
            text = " ".join(word[0] for word in span)
            # Numbers must match exactly: Page 2 is never an approximate Page 3.
            if ([c for c in text if c.isdigit()] == digits
                    and SequenceMatcher(None, wanted, text.lower()).ratio() >= 0.8):
                left = min(w[1] for w in span); top = min(w[2] for w in span)
                right = max(w[1] + w[3] for w in span); bottom = max(w[2] + w[4] for w in span)
                x, y = desktop.to_model(((left + right) / 2, (top + bottom) / 2))
                found.append({"text": text, "x": x, "y": y, "approximate": True,
                              "box": [*desktop.to_model((left, top)), *desktop.to_model((right, bottom))]})
    return found
