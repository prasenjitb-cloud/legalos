"""Search Act section excerpts with BM25."""

import re

import langchain_text_splitters
import rank_bm25


# Maximum characters in one searchable excerpt.
_EXCERPT_CHARACTERS = 1200


def _tokens(text: str) -> list[str]:
    """Split text into lowercase words and numbers.

    Args:
        text: Text to tokenize.

    Returns:
        list[str]: Lowercase alphanumeric tokens.
    """
    return re.findall(r"[a-z0-9]+", text.lower())


def build_index(sections: list[dict]) -> dict:
    """Cut every section into excerpts and build one BM25 index for the Act.

    Args:
        sections: Sections of one Act.

    Returns:
        dict: Section number of each excerpt and the BM25 index over them.
    """
    splitter = langchain_text_splitters.RecursiveCharacterTextSplitter(
        chunk_size=_EXCERPT_CHARACTERS, chunk_overlap=0
    )
    excerpt_sections = []
    excerpt_tokens = []
    for section in sections:
        for excerpt in splitter.split_text(section["text"]):
            excerpt_sections.append(section["section"])
            # Section number and title are searchable with every excerpt.
            excerpt_tokens.append(_tokens(f"section {section['section']} {section['title']} {excerpt}"))
    return {"sections": excerpt_sections, "bm25": rank_bm25.BM25Okapi(excerpt_tokens)}


def search_sections(act: dict, query: str, k: int) -> list[str]:
    """Return section numbers of the best-matching excerpts, best first.

    A long section can appear more than once when several of its excerpts match.

    Args:
        act: Loaded Act with its `keyword_index`.
        query: Search text.
        k: Maximum number of excerpts.

    Returns:
        list[str]: Section number of each top excerpt.
    """
    index = act["keyword_index"]
    scores = index["bm25"].get_scores(_tokens(query))
    # Best score first; ties keep the Act's own order.
    ranked = sorted(range(len(scores)), key=lambda position: -scores[position])
    return [index["sections"][position] for position in ranked[:k] if scores[position] > 0]
