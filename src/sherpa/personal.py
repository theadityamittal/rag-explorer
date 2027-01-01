"""Spot what's personal in a text: somebody's name, or a private detail."""

from __future__ import annotations

import re

# Names that are also everyday words. These count only with a capital in mid-sentence
_ALSO_WORDS = frozenset(
    [
        "will",
        "may",
        "mark",
        "grace",
        "hope",
        "joy",
        "faith",
        "art",
        "rose",
        "bill",
        "sue",
        "pat",
        "rob",
        "chance",
        "dawn",
        "summer",
        "april",
        "june",
        "august",
        "guy",
        "drew",
        "gene",
        "jack",
        "max",
        "ray",
        "sky",
        "star",
        "sunny",
        "van",
        "an",
        "my",
        "so",
        "do",
    ]
)

# English only, because questions to coordinators are written in English unless they
# use another language. It misses plenty. The volunteer also sees what was sent
_PRIVATE = re.compile(
    r"\b(surger(?:y|ies)|illness(?:es)?|diseases?|diagnos\w+|cancer|diabet\w+|"
    r"pregnan\w+|medications?|therapy|therapist|depress(?:ed|ion)|anxiety|disabilit\w+|"
    r"hiv|chemo\w*|epilep\w+|seizures?|asthma\w*|hospitali[sz]ed|disorders?|"
    r"syndrome|autis\w+|adhd|dementia|arthritis|migraines?|miscarriage|rehab|"
    r"addict(?:ed|ion)?|immigration|asylum|undocumented|visa|criminal record|"
    r"convict(?:ed|ion)|arrested|probation|parole|divorced?|bankrupt\w*|"
    r"unemployed|food stamps|religion|my faith)\b",
    re.IGNORECASE,
)


def has_name(name: str, words: str) -> bool:
    """Whether someone's name is in a text, as a word of its own."""
    for part in set(name.split()):
        if len(part) < 2:
            continue
        if part.casefold() in _ALSO_WORDS:
            if re.search(rf"(?<![.!?:] )(?<!^)\b{re.escape(part.title())}\b", words):
                return True
        elif re.search(rf"\b{re.escape(part)}\b", words, re.IGNORECASE):
            return True
    return False


def private_words(words: str) -> list[str]:
    """Words that point to someone's health, legal or money matters."""
    return list(dict.fromkeys(m.lower() for m in _PRIVATE.findall(words)))
