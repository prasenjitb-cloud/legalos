"""Find the small set of things a user wants answered."""

import pydantic

from chatbot.legalos_rag.agents import model


class Asks(pydantic.BaseModel):
    """Model output for the user's asks."""

    asks: list[str] = pydantic.Field(min_length=1, max_length=3)


def find_asks(question: str, slm, prompt_template: str) -> list[str]:
    """Return plain-language asks for a question.

    Args:
        question: User's complete question.
        slm: Phase-two Ollama model.
        prompt_template: Prompt with a `{question}` placeholder.

    Returns:
        list[str]: One to three asks.
    """
    # Ask the answer model what to answer; fall back to the whole question.
    try:
        return model.call(slm, prompt_template.format(question=question), Asks).asks
    except Exception:
        return [question]
