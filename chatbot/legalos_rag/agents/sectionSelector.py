"""Choose the sections that directly answer each ask."""

from typing import Literal

import pydantic

from chatbot.legalos_rag.agents import model
import chatbot.legalos_rag.sources.acts as acts_module


# Sections the model chooses from.
_CANDIDATES = 4
# Characters of each section shown as a preview.
_PREVIEW_CHARACTERS = 150


def _schema(section_ids: list[str]) -> type[pydantic.BaseModel]:
    # The model can only name IDs we showed it, and picks one or two.
    allowed = Literal[tuple(section_ids)]
    return pydantic.create_model(
        "SectionChoice", chosen=(list[allowed], pydantic.Field(min_length=1, max_length=2))
    )


def select_sections(ask: str, question: str, sections: list[dict], slm,
                    prompt_template: str) -> list[dict]:
    """Select one or two of the top four sections for one ask.

    Args:
        ask: One thing the user wants answered.
        question: Original user question.
        sections: Retrieved sections, best first.
        slm: Phase-two Ollama model.
        prompt_template: Prompt with question, ask, and sections placeholders.

    Returns:
        list[dict]: Chosen sections, or the top four on failure.
    """
    candidates = sections[:_CANDIDATES]
    if not candidates:
        return []
    # Show each candidate as E1, E2, ... with its part that best matches the ask.
    ids = [f"E{i}" for i in range(1, len(candidates) + 1)]
    lines = "\n".join(
        f"{key}. Section {item['section']} ({item['title']}): "
        f"{acts_module.best_window(item['text'], ask, _PREVIEW_CHARACTERS, _PREVIEW_CHARACTERS)}"
        for key, item in zip(ids, candidates)
    )
    prompt = prompt_template.format(question=question, ask=ask, sections=lines)
    # Map chosen IDs back to sections; fall back to all four.
    try:
        result = model.call(slm, prompt, _schema(ids))
        by_id = dict(zip(ids, candidates))
        return [by_id[key] for key in dict.fromkeys(result.chosen)] or candidates
    except Exception:
        return candidates
