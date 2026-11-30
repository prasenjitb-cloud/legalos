"""Write plain-language sentences, each backed by an exact quote from its section."""

from typing import Literal

import pydantic

from chatbot.legalos_rag.agents import model
from chatbot.legalos_rag.answer import checks
import chatbot.legalos_rag.sources.acts as acts_module


# Characters of a long section shown to the writer.
_WINDOW_CHARACTERS = 1500
# Distance between candidate windows.
_WINDOW_STEP = 500
# Characters shown when no window matches the ask.
_FALLBACK_CHARACTERS = 2500
# Added to the prompt when every sentence failed the checks.
_RETRY_NOTE = ("\nPrevious sentences failed the quote or number checks. Quote exact words from the "
               "section and use only numbers it states. Return the JSON object now.")


def _schema(section_ids: list[str]) -> type[pydantic.BaseModel]:
    # Each sentence must name one of the given section numbers and quote it.
    allowed = Literal[tuple(section_ids)]

    class Sentence(pydantic.BaseModel):
        text: str = pydantic.Field(max_length=300)
        section: allowed
        quote: str = pydantic.Field(max_length=400)

    class Answer(pydantic.BaseModel):
        lead: str = pydantic.Field(max_length=250)
        sentences: list[Sentence] = pydantic.Field(min_length=1, max_length=3)

    return Answer


def _checked(result, by_id: dict, question: str) -> tuple[list[dict], list[dict]]:
    """Split the model's sentences into kept and dropped.

    Args:
        result: Parsed writer output.
        by_id: Section number mapped to section.
        question: Original question.

    Returns:
        tuple: Kept sentences and dropped sentences.
    """
    kept = []
    dropped = []
    for item in result.sentences:
        section = by_id.get(item.section)
        if section is None or not checks.valid_sentence(item.text, item.quote, section["text"], question):
            # Keep what was dropped so the log shows it.
            dropped.append({"text": item.text, "quote": item.quote, "section": item.section})
            continue
        text = item.text.strip()
        # End every sentence cleanly so the composed reply reads well.
        if not text.endswith((".", "!", "?")):
            text += "."
        kept.append({"text": text, "quote": item.quote.strip(), "section": section})
    return kept, dropped


def write(ask: str, question: str, sections: list[dict], slm,
          prompt_template: str) -> dict:
    """Write and check one ask's answer, retrying once if nothing passes.

    Args:
        ask: One user ask.
        question: Original question with the person's facts.
        sections: Sections selected for the ask.
        slm: Phase-two Ollama model.
        prompt_template: Prompt with question, ask, and sections placeholders.

    Returns:
        dict: Checked lead and sentences, dropped sentences, and source sections.
    """
    if not sections:
        return {"lead": "", "sentences": [], "dropped": [], "sections": []}
    # Sections are named by their own numbers; long ones show the part that fits the ask.
    by_id = {item["section"]: item for item in sections}
    text = "\n\n".join(
        f"Section {item['section']} ({item['title']}):\n"
        f"{acts_module.best_window(item['text'], ask, _WINDOW_CHARACTERS, _WINDOW_STEP, _FALLBACK_CHARACTERS)}"
        for item in sections
    )
    prompt = prompt_template.format(question=question, ask=ask, sections=text)
    schema = _schema(list(by_id))
    result = None
    sentences = []
    dropped = []
    # Try once, and once more with a note if every sentence failed.
    for attempt_prompt in (prompt, prompt + _RETRY_NOTE):
        try:
            result = model.call(slm, attempt_prompt, schema)
        except Exception:
            continue
        sentences, failed = _checked(result, by_id, question)
        dropped += failed
        if sentences:
            break
    # Keep the one-line lead only if it agrees with the kept sentences.
    lead = result.lead.strip() if result is not None and checks.valid_lead(result.lead, sentences, question) else ""
    return {"lead": lead, "sentences": sentences, "dropped": dropped, "sections": sections}
