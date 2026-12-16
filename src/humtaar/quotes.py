"""Finding a model's quote in the original text, down to the character.

Models copy quotes imperfectly: curly quotes, collapsed whitespace, a skipped
middle marked with an ellipsis, different capitalisation. We forgive exactly
those differences and nothing else. A quote that cannot be found is treated as
invented, and its Claim is dropped.
"""

from __future__ import annotations

import re

_SAME = {"‘": "'", "’": "'", "“": '"', "”": '"', " ": " "}
_ELLIPSIS = re.compile(r"\.\.\.|…")
MIN_QUOTE_CHARS = 8


def _normalise(text: str) -> tuple[str, list[int]]:
    """Normalised text, and the original offset of each normalised character."""
    chars: list[str] = []
    origin: list[int] = []
    for i, ch in enumerate(text):
        ch = _SAME.get(ch, ch)
        if ch.isspace():
            if not chars or chars[-1] == " ":
                continue
            chars.append(" ")
            origin.append(i)
            continue
        for low in ch.lower():
            chars.append(low)
            origin.append(i)
    return "".join(chars), origin


def find_span(quote: str, text: str) -> tuple[int, int] | None:
    """(start, end) in text covering the quote, or None if it is not there."""
    fragments = []
    for raw in _ELLIPSIS.split(quote):
        norm = _normalise(raw)[0].strip(" \"'")
        if norm:
            fragments.append(norm)
    if sum(len(f) for f in fragments) < MIN_QUOTE_CHARS:
        return None
    haystack, origin = _normalise(text)
    pos, first = 0, None
    for frag in fragments:
        found = haystack.find(frag, pos)
        if found < 0:
            return None
        if first is None:
            first = found
        pos = found + len(frag)
    return origin[first], origin[pos - 1] + 1
