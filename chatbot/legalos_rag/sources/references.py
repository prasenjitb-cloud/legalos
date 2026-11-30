"""Find sections that a question names by number."""

import re

import chatbot.legalos_rag.sources.acts as acts_module


# Section references such as section 13B or sections 9 and 10.
_SECTION = re.compile(r"\bsections?\s+(\d+[A-Za-z]?(?:\s*(?:,|and)\s*\d+[A-Za-z]?)*)", re.I)


def resolve(acts: dict, question: str, act_id: str) -> list[dict]:
    """Return the sections of one Act that the question names.

    Args:
        acts: Loaded Acts.
        question: User question.
        act_id: Act chosen by retrieval.

    Returns:
        list[dict]: Named section records, in the order they appear.
    """
    act = acts[act_id]
    sections = {item["section"]: item for item in act["sections"]}
    # Collect every number after "section" or "sections".
    numbers = []
    for match in _SECTION.finditer(question):
        numbers.extend(re.findall(r"\d+[A-Za-z]?", match.group(1)))
    # Keep each existing section once.
    return [acts_module.section_record(act, sections[number.upper()])
            for number in dict.fromkeys(numbers) if number.upper() in sections]
