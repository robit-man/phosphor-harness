"""Small, local decision model for bounded host observations."""
from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path
import re


def features(text):
    """Shared with the offline fitter. Words, word pairs and subword features."""
    words = re.findall(r"\w+", text.casefold())
    counts = Counter(words)
    counts.update(" ".join(pair) for pair in zip(words, words[1:]))
    for word in words:
        padded = "^" + word + "$"
        counts.update(padded[i:i + 3] for i in range(len(padded) - 2))
    return counts


@lru_cache(maxsize=1)
def policy():
    return json.loads(Path(__file__).with_suffix(".json").read_text())


def select_read(transcript, available):
    """Return a single offered read or abstain. Prediction never grants authority."""
    model = policy()
    weights = model["weights"]
    counts = features(transcript)
    scores = [0.0] * len(model["labels"])
    norm = 0.0
    for token, count in counts.items():
        if token not in weights:
            continue
        scale, *row = weights[token]
        value = (1 + math.log(count)) * scale
        norm += value * value
        for i, weight in enumerate(row):
            scores[i] += value * weight
    if not norm:
        return None
    logits = [bias + score / math.sqrt(norm) for bias, score in zip(model["bias"], scores)]
    top = max(logits)
    confidence = 1 / sum(math.exp(score - top) for score in logits)
    name = model["labels"][logits.index(top)]
    if name in available and confidence >= model["threshold"]:
        return name
    return None
