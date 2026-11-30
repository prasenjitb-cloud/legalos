"""Load the Act sections used to answer questions."""

import json
import pathlib
import re

import chatbot.legalos_rag.retrieval.keywordSearch as keyword_search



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

