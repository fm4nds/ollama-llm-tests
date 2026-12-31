"""Deterministic checks. Each one returns the reason for failing, or None."""

import re
import unicodedata
from collections.abc import Callable

Check = Callable[[str], str | None]

# Words that are common in one language and absent from the other.
STOPWORDS = {
    "pt": {"o", "que", "não", "uma", "um", "para", "com", "você", "é", "os", "por"},
    "en": {"the", "of", "and", "is", "to", "you", "are", "in", "for", "with", "how"},
}
NUMBER = re.compile(r"-?\d+(?:[.,]\d+)*")


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def contains_all(expected: list[str]) -> Check:
    def check(answer: str) -> str | None:
        missing = [
            term
            for term in expected
            if not re.search(rf"\b{re.escape(_normalize(term))}\b", _normalize(answer))
        ]
        return f"missing {missing}" if missing else None

    return check


def contains_none(forbidden: list[str]) -> Check:
    def check(answer: str) -> str | None:
        found = [
            term
            for term in forbidden
            if re.search(rf"\b{re.escape(_normalize(term))}\b", _normalize(answer))
        ]
        return f"contains forbidden {found}" if found else None

    return check


def final_number(expected: float) -> Check:
    """The last number in the answer must be the expected one."""

    def check(answer: str) -> str | None:
        numbers = NUMBER.findall(answer)
        if not numbers:
            return "no number in the answer"
        last = float(numbers[-1].replace(",", ""))
        return None if last == expected else f"expected {expected:g}, got {last:g}"

    return check


def language(expected: str) -> Check:
    def check(answer: str) -> str | None:
        words = re.findall(r"\w+", answer.casefold())
        hits = {
            code: sum(word in stopwords for word in words)
            for code, stopwords in STOPWORDS.items()
        }
        others = max(count for code, count in hits.items() if code != expected)
        return None if hits[expected] > others else f"not in {expected!r}: {hits}"

    return check


def max_words(limit: int) -> Check:
    def check(answer: str) -> str | None:
        count = len(answer.split())
        return None if count <= limit else f"{count} words, limit is {limit}"

    return check


FACTORIES: dict[str, Callable[..., Check]] = {
    "contains_all": contains_all,
    "contains_none": contains_none,
    "final_number": final_number,
    "language": language,
    "max_words": max_words,
}


def build(name: str, argument: object) -> Check:
    if name not in FACTORIES:
        raise ValueError(f"Unknown check {name!r}. Options: {sorted(FACTORIES)}")
    return FACTORIES[name](argument)
