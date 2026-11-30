"""Split a question into complete, independent legal questions."""

import pydantic

from chatbot.legalos_rag.agents import model


class Part(pydantic.BaseModel):
    """One question part."""

    question: str


class Split(pydantic.BaseModel):
    """Model output for question splitting."""

    parts: list[Part] = pydantic.Field(min_length=1, max_length=4)


def split_question(question: str, slm, prompt_template: str) -> list[str]:
    """Return the model's question parts, or the original question on failure.

    Args:
        question: User's complete question.
        slm: Phase-one Ollama model.
        prompt_template: Prompt with a `{question}` placeholder.

    Returns:
        list[str]: Complete question parts.
    """
    # Ask the phase-one model for parts; fall back to the whole question.
    try:
        result = model.call(slm, prompt_template.format(question=question), Split)
        return [part.question.strip() for part in result.parts if part.question.strip()]
    except Exception:
        return [question]
