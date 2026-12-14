"""Small text-processing helpers used by the feature extractor."""

import re

WORD_PATTERN = re.compile(r"[a-z0-9]+")

STOPWORDS: frozenset[str] = frozenset(
    "a an the of to in on for and or is are was were be been by with as at from that this it its which what how why "
    "when who whom whose do does did can could should would will not no".split()
)


def words(text: str) -> list[str]:
    """Tokenize text into lowercase ASCII alphanumeric word tokens."""
    return WORD_PATTERN.findall(text.lower())
