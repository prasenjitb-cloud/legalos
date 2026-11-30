"""Find the best Act sections with keyword and vector search."""

import re

import qdrant_client.models

import chatbot.legalos_rag.queryRewriter as query_rewriter
import chatbot.legalos_rag.retrieval.keywordSearch as keyword_search
import chatbot.legalos_rag.sources.acts as acts_module
import langchain_huggingface
import langchain_qdrant
import qdrant_client


# Qdrant collection used by the existing corpus.
_COLLECTION = "central_acts"
# Embedding model used to build the existing vector database.
_EMBEDDINGS = "BAAI/bge-small-en"
# Reciprocal-rank fusion constant.
_RRF = 60
# Hits taken from each search.
_SEARCH_DEPTH = 10
# Sections returned to the answer step.
_MAX_SECTIONS = 8


def open_vectorstore(path: str):
    """Open the existing local vector database.

    Args:
        path: Qdrant database directory.

    Returns:
        langchain_qdrant.QdrantVectorStore: Existing vector store.
    """
    embeddings = langchain_huggingface.HuggingFaceEmbeddings(
        model_name=_EMBEDDINGS, encode_kwargs={"normalize_embeddings": True}
    )
    client = qdrant_client.QdrantClient(path=path)
    return langchain_qdrant.QdrantVectorStore(
        client=client, collection_name=_COLLECTION, embedding=embeddings
    )


def _words(text: str) -> set[str]:
    """Return lowercase alphanumeric words.

    Args:
        text: Text to tokenize.

    Returns:
        set[str]: Token set.
    """
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _vector_sections(act: dict, vectorstore, query: str) -> list[str]:
    """Run vector search on one Act's PDF and map each chunk to its section.

    Args:
        act: Loaded Act.
        vectorstore: Existing Qdrant vector store.
        query: Search query.

    Returns:
        list[str]: Section numbers ranked by vector similarity.
    """
    # Only search chunks from this Act's PDF.
    filter_ = qdrant_client.models.Filter(must=[qdrant_client.models.FieldCondition(
        key="metadata.file_name", match=qdrant_client.models.MatchValue(value=act["source_file"])
    )])
    chunks = vectorstore.similarity_search(query, k=_SEARCH_DEPTH, filter=filter_)
    sections = []
    for chunk in chunks:
        # A chunk belongs to the section on its page that shares the most words with it.
        page = int(chunk.metadata.get("page_label", chunk.metadata.get("page", -1)))
        chunk_words = _words(chunk.page_content)
        candidates = [item for item in act["sections"] if page in item["pages"]]
        if not candidates:
            continue
        section = max(candidates, key=lambda item: len(chunk_words & _words(item["text"])))
        if section["section"] not in sections:
            sections.append(section["section"])
    return sections


def _choose_act(acts: dict, vectorstore, queries: list[str], question: str) -> dict:
    """Pick the Act the question is about.

    Args:
        acts: Loaded Acts.
        vectorstore: Existing Qdrant vector store.
        queries: Search phrases.
        question: User question.

    Returns:
        dict: The chosen Act.
    """
    # A question that names an Act ("Hindu Marriage Act") uses that Act.
    for act in acts.values():
        if any(re.search(rf"\b{re.escape(alias)}\b", question, re.I) for alias in act["aliases"]):
            return act
    # Otherwise the Acts vote: closest PDF chunks across all Acts, 1 / (60 + rank) each.
    by_file = {act["source_file"]: act for act in acts.values()}
    filter_ = qdrant_client.models.Filter(must=[qdrant_client.models.FieldCondition(
        key="metadata.file_name", match=qdrant_client.models.MatchAny(any=list(by_file))
    )])
    votes = {}
    for query in queries:
        chunks = vectorstore.similarity_search(query, k=_SEARCH_DEPTH, filter=filter_)
        for rank, chunk in enumerate(chunks, 1):
            act_id = by_file[chunk.metadata["file_name"]]["act_id"]
            votes[act_id] = votes.get(act_id, 0) + 1 / (_RRF + rank)
    return acts[max(votes, key=votes.get)] if votes else next(iter(acts.values()))


def retrieve(acts: dict, vectorstore, question: str, rewrite_model) -> tuple[list[str], list[dict]]:
    """Return the top sections of the Act that best matches the question.

    Args:
        acts: Loaded Acts.
        vectorstore: Existing Qdrant vector store.
        question: User question.
        rewrite_model: Phase-one model used by the query rewriter.

    Returns:
        tuple: Search phrases used, and up to eight sections of the chosen Act, best first.
    """
    # The question plus two legal-language search phrases.
    queries = query_rewriter.rewrite_and_expand(question, rewrite_model)
    # First decide the Act, then rank only its sections.
    act = _choose_act(acts, vectorstore, queries, question)
    sections = {item["section"]: item for item in act["sections"]}
    scores = {}
    records = {}
    for query in queries:
        # Each keyword or vector hit adds 1 / (60 + rank) to its section.
        keyword_hits = keyword_search.search_sections(act, query, _SEARCH_DEPTH)
        vector_hits = _vector_sections(act, vectorstore, query)
        for hits in (keyword_hits, vector_hits):
            for rank, number in enumerate(hits, 1):
                record = acts_module.section_record(act, sections[number])
                scores[record["source_id"]] = scores.get(record["source_id"], 0) + 1 / (_RRF + rank)
                records[record["source_id"]] = record
    if not scores:
        return queries, []
    # Give a small bonus to sections whose title names the user's topic.
    question_words = _words(question)
    for identifier, record in records.items():
        scores[identifier] += 0.05 * len(question_words & _words(record["title"]))
    ranked = sorted(scores, key=scores.get, reverse=True)
    return queries, [records[identifier] for identifier in ranked[:_MAX_SECTIONS]]
