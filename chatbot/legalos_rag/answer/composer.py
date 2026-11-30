"""Compose concise prose and verified relevant-law quotations."""

import re


# Longest answer, in words, before "Relevant law".
_MAX_WORDS = 220
# Reply when no sentence passed the checks.
_NOT_FOUND = "I could not find a supported answer to this in the law I have."


def _similar(left: str, right: str) -> bool:
    """Return whether two sentences substantially repeat one another.

    Args:
        left: First sentence.
        right: Second sentence.

    Returns:
        bool: Whether their word overlap is at least one half.
    """
    words_left = set(re.findall(r"[a-z0-9]+", left.lower()))
    words_right = set(re.findall(r"[a-z0-9]+", right.lower()))
    return bool(words_left and len(words_left & words_right) / len(words_left | words_right) >= .5)


def _quote(text: str, limit: int = 60) -> str:
    """Trim a source quote at a word boundary.

    Args:
        text: Exact section text.
        limit: Maximum quote words.

    Returns:
        str: Short exact quote.
    """
    words = text.strip().split()
    return " ".join(words[:limit]) + ("..." if len(words) > limit else "")


def compose(parts: list[dict]) -> str:
    """Compose answer prose followed by up to five source quotations.

    Args:
        parts: Validated ask answers.

    Returns:
        str: Chatbot reply with an answer and relevant law.
    """
    sentences = []
    quotes = []
    for part in parts:
        if part["lead"]:
            sentences.append((part["lead"], part["sentences"]))
        for sentence in part["sentences"]:
            if not any(_similar(sentence["text"], old[0]) for old in sentences):
                sentences.append((sentence["text"], [sentence]))
            quote = sentence["quote"]
            if not any(quote.lower() in old.lower() or old.lower() in quote.lower() for old in quotes):
                quotes.append(quote)
    # Stop adding whole sentences once the answer reaches 220 words.
    kept = []
    for text, _ in sentences:
        if kept and len(" ".join(kept + [text]).split()) > _MAX_WORDS:
            break
        kept.append(text)
    answer = " ".join(kept)
    # Say so plainly when no sentence could be backed by the law.
    if not answer:
        return _NOT_FOUND
    law = []
    seen_sections = set()
    for part in parts:
        for sentence in part["sentences"]:
            section = sentence["section"]
            if section["section"] in seen_sections:
                continue
            seen_sections.add(section["section"])
            law.append(f"Section {section['section']} ({section['title']}): \"{_quote(sentence['quote'])}\"")
            if len(law) == 5:
                break
        if len(law) == 5:
            break
    return answer + ("\n\nRelevant law:\n" + "\n".join(law) if law else "")
