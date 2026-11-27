"""Conservative word-level postprocessing for the Deepgram-compatible routes."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable
from functools import cache
from importlib.resources import files
import json
import logging
import os
from pathlib import Path
import re
import unicodedata

from starlette.datastructures import QueryParams
from wordfreq import zipf_frequency

from .asr import Word

DEFAULT_THRESHOLD = 0.18
MAX_KEY_LENGTH = 50
_BOOST = re.compile(r":[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)$")
_WORD = re.compile(r"(?P<prefix>[^\w]*)(?P<body>\w(?:.*\w)?)(?P<suffix>[^\w]*)")
_ELISION = re.compile(r"^(?:[cdjlmnst]|qu|jusqu|lorsqu|puisqu)['’]", re.IGNORECASE)
_SOUNDEX_DIGITS = str.maketrans("bfpvcgjkqsxzdtlmnr", "111122222222334556")


def query_keyterms(params: QueryParams) -> list[str]:
    return params.getlist("keyterm") + [
        _BOOST.sub("", value.strip()) for value in params.getlist("keywords")
    ]


@cache
def _glossary():
    data = json.loads(
        files(__package__).joinpath("data/finance-glossary.json").read_text(encoding="utf-8")
    )
    aliases = {
        alias.lower(): entry["canonical"]
        for entry in data["terms"]
        for alias in entry["aliases"]
    }
    pattern = "|".join(map(re.escape, sorted(aliases, key=len, reverse=True)))
    return re.compile(rf"\b(?:{pattern})\b", re.IGNORECASE), aliases


def _key(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in decomposed if char.isalnum())


def _soundex(key: str) -> str:
    if not key.isascii() or not key.isalpha():
        return ""
    letters = key.translate(_SOUNDEX_DIGITS)
    digits = []
    previous = letters[0]
    for code in letters[1:]:
        if code != previous and code.isdigit():
            digits.append(code)
        if code not in "hw":
            previous = code
        if len(digits) == 3:
            break
    return key[0] + "".join(digits).ljust(3, "0")


def _distance(left: str, right: str) -> int:
    # Myers bit-vector edit distance. The key is bounded to 50 characters.
    masks = {}
    for index, char in enumerate(left):
        masks[char] = masks.get(char, 0) | (1 << index)
    high = 1 << (len(left) - 1)
    positive, negative, distance = -1, 0, len(left)
    for char in right:
        equal = masks.get(char, 0)
        vertical = equal | negative
        horizontal = (((equal & positive) + positive) ^ positive) | equal
        up = negative | ~(horizontal | positive)
        down = positive & horizontal
        distance += bool(up & high) - bool(down & high)
        up = (up << 1) | 1
        negative = up & vertical
        positive = (down << 1) | ~(vertical | up)
    return distance


def _plain(text: str) -> bool:
    return all(
        char.isalnum() or unicodedata.category(char).startswith("M") or char in " '-’&"
        for char in text
    )


def _merged(words: list[Word], text: str) -> Word:
    return Word(text, words[0].start, words[-1].end, min(word.confidence for word in words))


class VocabularyCorrector:
    def __init__(
        self,
        keyterms: Iterable[str] = (),
        *,
        glossary: bool = True,
        threshold: float = DEFAULT_THRESHOLD,
    ):
        self.glossary = glossary
        self.threshold = threshold
        self.spellings = {}
        self.exact = {}
        self.fuzzy = []
        for raw in keyterms:
            term = " ".join(raw.split())
            key = _key(term)
            if not key or len(key) > MAX_KEY_LENGTH or not _plain(term):
                continue
            if len(key) < 4 and not (term.isalpha() and term.isupper()):
                continue
            if len(key) < 4:
                self.exact.setdefault(term, term)
                continue
            spelling = term.lower()
            self.spellings.setdefault(spelling, term)
            if key in self.exact:
                continue
            self.exact[key] = term
            if key.isascii() and key.isalpha():
                self.fuzzy.append((key, term, _soundex(key), len(term.split())))

    @classmethod
    def from_query(cls, params: QueryParams) -> VocabularyCorrector:
        defaults = []
        if path := os.environ.get("ANARLOG_NPU_VOCAB_FILE"):
            try:
                defaults = Path(path).read_text(encoding="utf-8-sig").splitlines()
            except (OSError, UnicodeError):
                logging.getLogger(__name__).warning("Could not read ANARLOG_NPU_VOCAB_FILE")
        threshold = DEFAULT_THRESHOLD
        if raw := os.environ.get("ANARLOG_NPU_KEYTERM_THRESHOLD"):
            try:
                threshold = float(raw)
            except ValueError:
                pass
            if not 0 <= threshold <= 1:
                threshold = DEFAULT_THRESHOLD
        return cls(
            [*query_keyterms(params), *defaults],
            glossary=os.environ.get("ANARLOG_NPU_GLOSSARY", "").strip().lower() != "off",
            threshold=threshold,
        )

    def _fuzzy_match(self, key: str, parts: list[str]) -> tuple[float, str] | None:
        if not self.threshold or not 4 <= len(key) <= MAX_KEY_LENGTH:
            return None
        if not key.isascii() or not key.isalpha():
            return None
        phonetic = _soundex(key)
        apostrophes = sum(part.count("'") + part.count("’") for part in parts)
        best = None
        for target, term, sound, word_count in self.fuzzy:
            if apostrophes != term.count("'") + term.count("’"):
                continue
            length = max(len(key), len(target))
            if abs(len(key) - len(target)) > max(2, length * 0.25):
                continue
            distance = _distance(key, target)
            ratio = distance / length
            score = ratio * 0.3 if phonetic == sound else ratio
            if ratio > 0.25 or score >= self.threshold or (best and score >= best[0]):
                continue
            if distance > 1 or ratio > 0.10 or word_count != len(parts):
                if any(
                    zipf_frequency(part, lang, wordlist="small") >= 4
                    for part in parts
                    for lang in ("en", "fr")
                ):
                    continue
            best = (score, term)
        return best

    def _match(self, parts: list[str]) -> tuple[float, str] | None:
        key = _key("".join(parts))
        exact = self.exact.get(key if len(key) >= 4 else " ".join(parts))
        return (0.0, exact) if exact else self._fuzzy_match(key, parts)

    def _keyterms(self, words: list[Word]) -> tuple[list[Word], list[bool]]:
        pieces = [_WORD.fullmatch(unicodedata.normalize("NFC", word.word)) for word in words]
        result = []
        protected = []
        index = 0
        while index < len(words):
            best = None
            parts = []
            for end in range(index, min(index + 3, len(words))):
                piece = pieces[end]
                if piece is None or (end > index and piece["prefix"]):
                    break
                body = piece["body"]
                if not _plain(body):
                    break
                parts.append(body)
                prefix = pieces[index]["prefix"]
                match = self._match(parts)
                if (match is None or match[0] > 0) and (elision := _ELISION.match(parts[0])):
                    remainder = [parts[0][elision.end():], *parts[1:]]
                    elided_match = self._match(remainder)
                    if elided_match and (match is None or elided_match[0] < match[0]):
                        match = elided_match
                        prefix += elision.group()
                if match and (best is None or match[0] <= best[0]):
                    best = (*match, end + 1, prefix, piece["suffix"])
                if piece["suffix"]:
                    break
            if best is None:
                result.append(words[index])
                protected.append(False)
                index += 1
                continue
            _, term, end, prefix, suffix = best
            span = words[index:end]
            replacement = prefix + term + suffix
            if replacement == " ".join(word.word for word in span):
                result.extend(span)
                protected.extend([True] * len(span))
            else:
                result.append(_merged(span, replacement))
                protected.append(True)
            index = end
        return result, protected

    def _finance(self, words: list[Word], protected: list[bool]) -> list[Word]:
        pattern, aliases = _glossary()
        text = " ".join(word.word for word in words)
        starts = []
        offset = 0
        for word in words:
            starts.append(offset)
            offset += len(word.word) + 1
        result = []
        index = 0
        group_start = group_end = cursor = 0
        parts = []

        def append_group() -> None:
            boundary = starts[group_end - 1] + len(words[group_end - 1].word)
            replacement = "".join(parts) + text[cursor:boundary]
            result.append(_merged(words[group_start:group_end], replacement))

        for match in pattern.finditer(text):
            value = match.group()
            key = value.lower()
            canonical = aliases.get(key)
            if canonical is None:
                continue
            replacement = self.spellings.get(key, self.spellings.get(canonical.lower(), canonical))
            if value == replacement:
                continue
            start = bisect_right(starts, match.start()) - 1
            end = bisect_right(starts, match.end() - 1)
            if any(protected[start:end]):
                continue
            # An ASR word may contain more than one alias, such as "dcf/ebitda".
            if parts and start >= group_end:
                append_group()
                index = group_end
                parts = []
            if not parts:
                result.extend(words[index:start])
                group_start = start
                cursor = starts[start]
            parts.extend((text[cursor:match.start()], replacement))
            group_end = end
            cursor = match.end()
        if parts:
            append_group()
            index = group_end
        result.extend(words[index:])
        return result

    def correct_words(self, words: list[Word]) -> list[Word]:
        if not words or (not self.exact and not self.glossary):
            return words
        corrected, protected = self._keyterms(words) if self.exact else (words, [False] * len(words))
        return self._finance(corrected, protected) if self.glossary else corrected
