"""Load the Act sections used to answer questions."""

import json
import pathlib
import re

import chatbot.legalos_rag.retrieval.keywordSearch as keyword_search


# Common words ignored when matching a section to an ask.
_STOP = {"a", "an", "and", "are", "as", "at", "be", "by", "can", "for", "from", "has", "have", "if",
         "in", "is", "it", "may", "must", "of", "on", "or", "that", "the", "their", "this", "to",
         "under", "was", "were", "what", "when", "where", "which", "will", "with", "would",
         "shall", "such", "they"}


def load_acts(config: dict) -> dict:
    """Read each configured Act once and build its keyword index.

    Args:
        config: Agentic configuration with `acts_directory` and `acts`.

    Returns:
        dict: Act ID mapped to its PDF name, aliases, sections and keyword index.
    """
    acts = {}
    for act_id in config["acts"]:
        path = pathlib.Path(config["acts_directory"]) / f"{act_id}.json"
        snapshot = json.loads(path.read_text(encoding="utf-8"))
        # Keep only the section fields the pipeline uses.
        # Some titles repeat the number ("4. Constitution of ..."); drop it.
        sections = [{"section": item["id"], "title": re.sub(r"^\s*\d+[A-Z]*\.\s*", "", item["title"]),
                     "text": item["text"], "pages": item["pages"]}
                    for item in snapshot["provisions"]]
        act = {"act_id": act_id, "source_file": snapshot["source_file"],
               "aliases": snapshot.get("aliases") or [], "sections": sections}
        # Build the keyword index once, at start-up.
        act["keyword_index"] = keyword_search.build_index(sections)
        acts[act_id] = act
    return acts


def section_record(act: dict, section: dict) -> dict:
    """Return a section tagged with its Act and a unique ID.

    Args:
        act: Loaded Act.
        section: One section of that Act.

    Returns:
        dict: Section fields plus `act_id` and `source_id`.
    """
    return {**section, "act_id": act["act_id"], "source_id": f"{act['act_id']}:{section['section']}"}


def _stems(text: str) -> set[str]:
    """Return content words plus their simple stems (desertion, deserted -> desert...).

    Args:
        text: Text to inspect.

    Returns:
        set[str]: Words and stems.
    """
    result = set()
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in _STOP:
            continue
        result.add(word)
        for suffix in ("ing", "ed", "es", "s"):
            if len(word) > len(suffix) + 2 and word.endswith(suffix):
                result.add(word[:-len(suffix)])
                break
    return result


def best_window(text: str, ask: str, size: int, step: int, fallback: int | None = None) -> str:
    """Return the part of a section that shares the most words with the ask.

    Args:
        text: Full section text.
        ask: What the user wants answered.
        size: Window length in characters.
        step: Distance between window starts.
        fallback: Characters to return when no window matches; defaults to `size`.

    Returns:
        str: The whole text if it is short, otherwise the best window.
    """
    if len(text) <= size:
        return text
    wanted = _stems(ask)
    best_score, best_text = 0, text[:fallback or size]
    for start in range(0, len(text), step):
        window = text[start:start + size]
        score = len(wanted & _stems(window))
        if score > best_score:
            best_score, best_text = score, window
    return best_text
