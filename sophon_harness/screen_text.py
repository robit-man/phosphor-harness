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

def visible_text(desktop, full, limit_chars=3000):
    """Summarize on-screen text top to bottom as 'x,y: text' in screenshot pixels."""
    rows, seen = [], set()
    for words in ocr_lines(full):
        text = " ".join(word[0] for word in words)
        left = min(word[1] for word in words)
        middle = sum(word[2] + word[4] / 2 for word in words) / len(words)
        x, y = desktop.to_model((left, middle))
        if sum(character.isalnum() for character in text) < 3 or (text.lower(), y // 8) in seen:
            continue
        seen.add((text.lower(), y // 8))
        rows.append((y, x, text))
    rows.sort()
    summary, used = [], 0
    for y, x, text in rows:
        line = f"{x},{y}: {text}"
        if used + len(line) > limit_chars:
            summary.append("[more text below; use find_text or zoom with grid]")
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
    if region is None:
        lines = ocr_lines(full)
    else:
        left, top, _, _ = region
        lines = [[(word, x + left, y + top, width, height) for word, x, y, width, height in line]
                 for line in ocr_lines(full.crop(region))]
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
    exact = list(matches)
    matches.extend(close for close in close_matches(desktop, lines, wanted)
                   if not any(abs(close["x"] - hit["x"]) < 12 and abs(close["y"] - hit["y"]) < 12 for hit in exact))
    unique = {}
    for match in matches:
        unique.setdefault((label_key(match["text"]), match["x"] // 6, match["y"] // 6), match)
    matches = sorted(unique.values(), key=lambda match: (match["y"], match["x"]))
    return matches[:limit], len(matches)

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
