"""Infer field boundaries from the current document without platform templates."""

import re
from collections import Counter
from dataclasses import dataclass
from itertools import islice

_GAPS = re.compile(r"[^\w]+")
_DIGITS = re.compile(r"\d+")
_MAX_GAPS = 12  # Limit candidate search, never truncate the actual message.
_MAX_CANDIDATES = 32


def _shape(value):
    return _DIGITS.sub(lambda match: "0" * len(match[0]), value)


@dataclass(frozen=True)
class Layout:
    prefix: str
    first: str
    second: str
    suffix: str
    time_index: int
    body_index: int
    shape: str

    @property
    def speaker_index(self):
        """Column indices are a permutation of 0, 1, 2 and sum to 3."""
        return 3 - self.time_index - self.body_index

    def extract(self, line):
        """Cut from the metadata ends so delimiters in free text are preserved."""
        if not line.startswith(self.prefix) or not line.endswith(self.suffix):
            return None
        data = line[len(self.prefix) : len(line) - len(self.suffix)]
        if self.body_index == 0:
            rest, sep, right = data.rpartition(self.second)
            left, gap, middle = rest.rpartition(self.first)
        else:
            left, gap, rest = data.partition(self.first)
            cut = rest.rpartition if self.body_index == 1 else rest.partition
            middle, sep, right = cut(self.second)
        if not gap or not sep:
            return None
        parts = left, middle, right
        stamp = parts[self.time_index]
        if _shape(stamp) != self.shape or not all(x.strip() for x in parts):
            return None
        return {
            "time": stamp,
            "speaker": parts[self.speaker_index],
            "text": parts[self.body_index],
        }


def _candidates(line):
    """Find candidate numeric columns from each end, without assuming their order."""
    if not any(c.isdecimal() for c in line):
        return
    for reverse in (False, True):
        data = line[::-1] if reverse else line
        gaps = list(islice(_GAPS.finditer(data), _MAX_GAPS))
        edge = gaps.pop(0).group() if gaps and not gaps[0].start() else ""
        suffix = ""
        if gaps and gaps[-1].end() == len(data):
            suffix = gaps.pop().group()
        for i, a in enumerate(gaps):
            first = data[len(edge) : a.start()]
            for b in gaps[i + 1 :]:
                second = data[a.end() : b.start()]
                for index, field in enumerate((first, second)):
                    if sum(c.isdecimal() for c in field) <= sum(c.isalpha() for c in field):
                        continue
                    if reverse:
                        yield Layout(
                            "",
                            b.group()[::-1],
                            a.group()[::-1],
                            edge[::-1],
                            2 - index,
                            0,
                            _shape(field[::-1]),
                        )
                    else:
                        yield Layout(edge, a.group(), b.group(), "", index, 2, _shape(field))
                    if index == 0:
                        # The free-text field can also lie between the metadata.
                        if reverse:
                            yield Layout(
                                suffix[::-1],
                                b.group()[::-1],
                                a.group()[::-1],
                                edge[::-1],
                                2,
                                1,
                                _shape(field[::-1]),
                            )
                        else:
                            yield Layout(edge, a.group(), b.group(), suffix, 0, 1, _shape(field))


def _score(layout, lines):
    names = Counter()
    hits = 0
    for line in lines:
        row = layout.extract(line)
        if row is not None:
            names[row["speaker"]] += 1
            hits += 1
    if not hits:
        return None
    # Prefer a stable, complete numeric structure and compact recurring identities.
    groups = len(_DIGITS.findall(layout.shape))
    specificity = len(layout.first) + len(layout.second) + len(layout.prefix) + len(layout.suffix)
    # A weaker split can leave the same piece of a separator on most names.
    # Prefer the complete boundary, without assuming which punctuation it uses.
    confidence = 1.0
    for edge in (0, -1):
        endings = Counter()
        for name, count in names.items():
            if not name[edge].isalnum():
                endings[name[edge]] += count
        if len(names) > 1 and max(endings.values(), default=0) * 2 > hits:
            confidence = 0.65
            break
    recurrence = 1 - len(names) / hits
    length = sum(len(name) * count for name, count in names.items()) / hits
    non_digit_fraction = (
        sum(
            count * (1 - sum(c.isdecimal() for c in name) / len(name))
            for name, count in names.items()
        )
        / hits
    )
    if not non_digit_fraction:
        return None
    # An identity enclosed on both sides by punctuation has stronger boundary
    # evidence than an arbitrary repeated word at the other end of a line.
    speaker_index = layout.speaker_index
    edges = layout.prefix, layout.first, layout.second, layout.suffix
    before, after = edges[speaker_index : speaker_index + 2]
    enclosure = bool(before and after and not before[-1].isspace() and not after[0].isspace())
    if not (before.strip() or after.strip()):
        confidence *= (1 + recurrence) / 2
    cohesion = 1 / abs(layout.time_index - speaker_index)
    return (
        hits * confidence * groups ** 0.5
        * (groups + recurrence + specificity**0.5 + cohesion / (1 + length) + enclosure)
        * non_digit_fraction
    )


def infer_layout(lines, *, reference=False):
    """Vote once per line, then verify frequent layouts on the whole document."""
    active = [line for line in lines if line.strip()]
    if reference:
        # Pool evidence from spacing variants for model guidance only.
        active = [" ".join(line.split()) for line in active]
    votes = Counter()
    for line in active:
        votes.update(dict.fromkeys(_candidates(line), 1))
    best = None
    best_score = None
    limit = _MAX_CANDIDATES if len(active) > _MAX_CANDIDATES else None
    candidates = votes.most_common(limit)
    # Prefer complete recurring numeric columns over fragments of those columns.
    compound = any(n >= 2 and len(_DIGITS.findall(c.shape)) > 1 for c, n in candidates)
    for layout, count in candidates:
        if compound and len(_DIGITS.findall(layout.shape)) == 1:
            continue
        if count < 2 and len(active) > 1:
            break
        score = _score(layout, active)
        if score is None:
            continue
        if best_score is None or score > best_score:
            best, best_score = layout, score
        elif score == best_score and best is not None:
            if any(layout.extract(line) != best.extract(line) for line in active):
                best = None
    # Reject a weak winner instead of selecting an inferior split that
    # happens to occur everywhere (for instance, part of a numeric field).
    if reference:
        return best
    if best and sum(best.extract(line) is not None for line in active) * 2 > len(active):
        return best
    return None
