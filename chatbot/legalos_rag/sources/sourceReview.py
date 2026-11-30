"""Check the Act section files against their official PDFs.

Run by hand when the files change; the chatbot does not call it.
"""

import argparse
import bisect
import collections
import hashlib
import json
import pathlib
import re

import pypdf


# Number of title words used to confirm a heading.
_HEADING_WORDS = 6
# Maximum missing-word share allowed in a section.
_MAX_MISSING_SHARE = 0.05
# Minimum missing-word allowance for short sections.
_MIN_MISSING_ALLOWED = 5
# Qualifiers that must survive extraction.
_QUALIFIERS = ("explanation", "exception", "illustration")
# Chapter-heading pattern.
_CHAPTER_LINE = re.compile(r"^CHAPTER\s+[IVXLC]+\b", re.IGNORECASE)
# Schedule-heading pattern.
_SCHEDULE_LINE = re.compile(r"^(?:THE\s+)?(?:[A-Z]+\s+)?SCHEDULE\b")
# Amendment-note words excluded from qualifier counts.
_NOTE_WORDS = ("subs", "ins", "omitted")
# Section-heading pattern.
_SECTION_LINE = re.compile(r"^(?:\d+\[)?(\d+[A-Z]*)\.?\s*\d*\[?[A-Za-z]")


# -------------------- PDF READING --------------------

def _read_pdf(pdf_path: pathlib.Path, last_section_page: int) -> tuple:
    """Read PDF words, page offsets, and section heading positions.

    Args:
        pdf_path: Path to the Act PDF.
        last_section_page: First page containing the final configured section.

    Returns:
        tuple: PDF words, page number per word, and heading offsets.
    """
    reader = pypdf.PdfReader(pdf_path)
    words, pages, headings = [], [], {}
    for page_number, page in enumerate(reader.pages, start=1):
        lines = [line.strip() for line in (page.extract_text() or "").splitlines() if line.strip()]
        in_chapter = False
        for line in lines:
            if page_number >= last_section_page and _SCHEDULE_LINE.match(line):
                return words, pages, headings
            section_line = _SECTION_LINE.match(line)
            if _CHAPTER_LINE.match(line):
                in_chapter = True
            elif in_chapter and section_line:
                in_chapter = False
            if in_chapter:
                continue
            if section_line:
                headings.setdefault((page_number, section_line.group(1)), len(words))
            page_words = re.findall(r"[a-z]+", line.lower())
            words.extend(page_words)
            pages.extend([page_number] * len(page_words))
    return words, pages, headings


# -------------------- PDF COMPARISON --------------------

def _review_source(source: dict, pdf_directory: pathlib.Path) -> dict:
    """Compare one snapshot with its source PDF.

    Args:
        source: Parsed snapshot object.
        pdf_directory: Directory containing Act PDFs.

    Returns:
        dict: Review record containing the Act ID, PDF hash, status, and findings.
    """
    pdf_path = pdf_directory / source["source_file"]
    findings = []
    source_sha256 = source["source_sha256"]
    if hashlib.sha256(pdf_path.read_bytes()).hexdigest() != source_sha256:
        findings.append({"section": None, "problem": "PDF hash does not match the snapshot"})
    sections = source["provisions"]
    words, pages, headings = _read_pdf(pdf_path, sections[-1]["pages"][0])

    positions = []
    previous = -1
    for section in sections:
        title_words = re.findall(r"[a-z]+", section["title"].lower())[:_HEADING_WORDS]
        position = headings.get((section["pages"][0], section["id"]))
        if position is None or position <= previous or words[position:position + len(title_words)] != title_words:
            positions.append(None)
        else:
            positions.append(position)
            previous = position

    def qualifier_counts(values: list[str]) -> collections.Counter:
        counts = collections.Counter()
        for index, word in enumerate(values):
            if word == "provided" and values[index + 1:index + 2] == ["that"]:
                counts["provided that"] += 1
            elif (word in _QUALIFIERS and values[index - 1:index] != ["the"]
                  and values[index + 1:index + 2] and values[index + 1] not in _NOTE_WORDS):
                counts[word] += 1
        return counts

    for index, section in enumerate(sections):
        start = positions[index]
        if start is None:
            findings.append({"section": section["id"], "problem": "heading not found in order on its first page"})
            continue
        following = [item for item in positions[index + 1:] if item is not None]
        end = min(following[0] if following else len(words),
                  bisect.bisect_right(pages, section["pages"][-1]))
        span = words[start:end]
        section_words = re.findall(r"[a-z]+", section["text"].lower())
        notes = {page: note for page, note in source.get("footnotes", {}).items()
                 if int(page) in section["pages"]}
        notes.update(section.get("footnotes", {}))
        for note in notes.values():
            section_words.extend(re.findall(r"[a-z]+", note.lower()))
        missing = sum((collections.Counter(span) - collections.Counter(section_words)).values())
        allowed = max(_MIN_MISSING_ALLOWED, int(len(span) * _MAX_MISSING_SHARE))
        if missing > allowed:
            findings.append({"section": section["id"],
                             "problem": f"{missing} of {len(span)} PDF words are missing from the section text"})
        pdf_qualifiers = qualifier_counts(span)
        snapshot_qualifiers = qualifier_counts(section_words)
        for qualifier, count in pdf_qualifiers.items():
            if count > snapshot_qualifiers[qualifier]:
                findings.append({"section": section["id"],
                                 "problem": f"'{qualifier}' appears {count} times in the PDF but "
                                             f"{snapshot_qualifiers[qualifier]} times in the section"})
    return {"act_id": source["act_id"], "source_sha256": source_sha256,
            "status": "failed" if findings else "passed", "findings": findings}


# -------------------- PUBLIC API --------------------

def review_sources(config: dict) -> dict:
    """Review configured snapshots against their PDFs.

    Args:
        config: Configuration with source, PDF, and review paths.

    Returns:
        dict: Review records for every configured Act.
    """
    source_directory = pathlib.Path(config["source_directory"])
    pdf_directory = pathlib.Path(config["pdf_directory"])
    reviews = []
    for entry in config["sources"]:
        snapshot = json.loads((source_directory / entry["snapshot_file"]).read_text(encoding="utf-8"))
        reviews.append(_review_source(snapshot, pdf_directory))
    return {"reviews": reviews}


# -------------------- ENTRY POINT --------------------

def main() -> None:
    """Review configured snapshots and write the review file.

    Args:
        None.
    """
    parser = argparse.ArgumentParser(description="Check pinned Act snapshots against PDFs")
    parser.add_argument("--config", required=True, help="Path to the source-review JSON config")
    args = parser.parse_args()
    config = json.loads(pathlib.Path(args.config).read_text(encoding="utf-8"))
    report = review_sources(config)
    review_path = pathlib.Path(config["review_file"])
    review_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for review in report["reviews"]:
        print(f"{review['act_id']}: {review['status']} ({len(review['findings'])} findings)")
    print(f"Source review written to {review_path}")


if __name__ == "__main__":
    main()
