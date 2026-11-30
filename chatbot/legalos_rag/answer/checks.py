"""Small safety checks for model-written sentences."""

import re


# Claims that the law says nothing about the topic.
_ABSENCE = re.compile(
    r"\b(?:not mentioned|not specified|not stated|no information|does not (?:say|mention|specify|state))\b",
    re.I,
)
# Number words that the law usually spells out.
_NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
    "fifteen": "15", "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50",
    "sixty": "60", "ninety": "90", "hundred": "100",
}


def _numbers(text: str) -> set[str]:
    """Return the numbers in text, with spelled-out numbers turned into digits.

    Args:
        text: Text to inspect.

    Returns:
        set[str]: Numbers as digit strings.
    """
    words = re.findall(r"[a-z]+|\d+(?:\.\d+)?", text.lower())
    return {_NUMBER_WORDS.get(word, word) for word in words
            if word in _NUMBER_WORDS or word[0].isdigit()}


def _plain(text: str) -> str:
    """Return lowercase words only, so punctuation and spacing are ignored.

    Args:
        text: Text to normalize.

    Returns:
        str: Words joined by single spaces.
    """
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


# Share of a sentence's words that must come from its quote or the question.
_SENTENCE_SUPPORT = 0.3
# Share of the lead's words that must come from the kept sentences or the question.
_LEAD_SUPPORT = 0.6
# Everyday words a sentence may add freely.
_FREE_WORDS = {"yes", "no", "you", "your", "can", "may", "must", "the", "a", "an", "and", "or", "to",
               "of", "in", "is", "are", "be", "it", "this", "that", "for", "if", "under", "law", "not"}


def _backed(text: str, support: str, share: float) -> bool:
    """Return whether enough of the text's words appear in the supporting text.

    Args:
        text: Sentence to check.
        support: Text it should be based on.
        share: Required share of words, from 0 to 1.

    Returns:
        bool: Whether the sentence stays close to its support.
    """
    available = set(_plain(support).split())
    words = [word for word in _plain(text).split() if word not in _FREE_WORDS]
    return sum(word in available for word in words) >= share * len(words)


def valid_sentence(text: str, quote: str, section_text: str, question: str) -> bool:
    """Check a generated sentence against its cited section.

    Args:
        text: Generated sentence.
        quote: Model-provided supporting quote.
        section_text: Full cited section text.
        question: Original question.

    Returns:
        bool: Whether the sentence is safe to use.
    """
    # Every part of the quote ("..." splits parts) must be in the section.
    source = _plain(section_text)
    parts = [_plain(part) for part in re.split(r"\.\.\.|…", quote)]
    parts = [part for part in parts if part]
    quote_found = bool(parts) and all(part in source for part in parts)
    # Numbers must come from the quote or the person's own question.
    numbers_backed = _numbers(text) <= (_numbers(quote) | _numbers(question))
    # The sentence must be based on its quote, not add new advice.
    based_on_quote = _backed(text, quote + " " + question, _SENTENCE_SUPPORT)
    # Do not claim the law is silent; the evidence may simply be incomplete.
    return quote_found and numbers_backed and based_on_quote and not _ABSENCE.search(text)


def valid_lead(text: str, sentences: list[dict], question: str) -> bool:
    """Check the one-line lead against the kept sentences.

    Args:
        text: Candidate lead.
        sentences: Validated answer sentences.
        question: Original question.

    Returns:
        bool: Whether the lead is safe to use.
    """
    sentence_text = " ".join(item["text"] for item in sentences)
    # The lead must say what the kept sentences say, not add new claims.
    backed = _backed(text, sentence_text + " " + question, _LEAD_SUPPORT)
    # The lead needs kept sentences behind it and no new numbers.
    return bool(sentences and text.strip() and backed and not _ABSENCE.search(text)
                and _numbers(text) <= (_numbers(sentence_text) | _numbers(question)))
