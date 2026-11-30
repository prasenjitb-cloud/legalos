"""LangGraph workflow for the RAG pipeline."""

from typing import Required, TypedDict

from langgraph.graph import END, START, StateGraph

from chatbot.legalos_rag import queryRewriter, runRag
from chatbot.legalos_rag.prompt.promptSchema import LegalAnswer
import chatbot.legalos_rag.agents.asksFinder as asks_finder
import chatbot.legalos_rag.agents.questionSplitter as question_splitter
import chatbot.legalos_rag.agents.sectionSelector as section_selector
import chatbot.legalos_rag.agents.writer as writer
import chatbot.legalos_rag.answer.composer as composer
import chatbot.legalos_rag.retrieval.retriever as retriever
import chatbot.legalos_rag.sources.references as references


class RAGState(TypedDict, total=False):
    """State shared by the RAG nodes."""

    query: Required[str]
    rewritten_queries: list[str]
    retrieved_chunks: str
    result: LegalAnswer | None
    final_prompt: str | None


def build_rag_graph(db_path: str, prompt_template: str, slm):
    """Compile the rewrite -> retrieve -> generate workflow."""

    def rewrite_query(state: RAGState) -> dict:
        # Create legal search variants from the user's question.
        queries = queryRewriter.rewrite_and_expand(state["query"], slm)
        return {"rewritten_queries": queries}

    def retrieve_chunks(state: RAGState) -> dict:
        # Retrieve context using all query variants.
        chunks = runRag.getFactsMulti(
            queries=state["rewritten_queries"],
            db_path=db_path,
        )
        return {"retrieved_chunks": chunks}

    def generate_answer(state: RAGState) -> dict:
        # Generate only when retrieval found context.
        chunks = state.get("retrieved_chunks", "")
        if not chunks:
            return {
                "result": None,
                "final_prompt": None,
            }

        result, final_prompt = runRag.invoker(
            slm,
            chunks,
            state["query"],
            prompt_template,
        )
        return {
            "result": result,
            "final_prompt": final_prompt,
        }

    # Keep the first graph linear. Routing will be added later.
    builder = StateGraph(RAGState)
    builder.add_node("rewrite", rewrite_query)
    builder.add_node("retrieve", retrieve_chunks)
    builder.add_node("generate", generate_answer)
    builder.add_edge(START, "rewrite")
    builder.add_edge("rewrite", "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)
    return builder.compile()


class AgenticState(TypedDict, total=False):
    """State passed through the three agentic nodes."""

    query: Required[str]
    parts: list[str]
    searches: list[dict]
    evidence: list[dict]
    asks: list[str]
    answers: list[dict]
    reply: str


def build_agentic_graph(acts: dict, vectorstore, phase_one_slm, answer_slm, prompts: dict):
    """Compile split -> retrieve -> answer for the agentic configuration."""

    def split_question(state: AgenticState) -> dict:
        # Split only when the question contains separate legal matters.
        parts = question_splitter.split_question(
            state["query"], phase_one_slm, prompts["splitter"]
        )
        return {"parts": parts}

    def retrieve_sections(state: AgenticState) -> dict:
        # Search once per part, keeping the full question for context.
        sections = []
        searches = []
        for part in state["parts"]:
            queries, found = retriever.retrieve(
                acts, vectorstore, f"{state['query']} {part}", phase_one_slm
            )
            # Remember each part's search phrases and results for the log.
            searches.append({"part": part, "queries": queries,
                             "sections": [item["source_id"] for item in found]})
            sections.extend(found)
        # Drop sections found for more than one part.
        unique = list({item["source_id"]: item for item in sections}.values())
        if not unique:
            return {"searches": searches, "evidence": []}
        # Put sections the question names ("section 13B") first.
        named = references.resolve(acts, state["query"], unique[0]["act_id"])
        named_ids = {item["source_id"] for item in named}
        rest = [item for item in unique if item["source_id"] not in named_ids]
        return {"searches": searches, "evidence": named + rest}

    def answer_question(state: AgenticState) -> dict:
        # Find asks, select sections for each ask, then compose the reply.
        asks = asks_finder.find_asks(state["query"], answer_slm, prompts["asks"])
        answers = []
        for ask in asks:
            selected = section_selector.select_sections(
                ask, state["query"], state.get("evidence", []), answer_slm, prompts["selector"]
            )
            answers.append(writer.write(
                ask, state["query"], selected, answer_slm, prompts["writer"]
            ))
        return {"asks": asks, "answers": answers, "reply": composer.compose(answers)}

    builder = StateGraph(AgenticState)
    builder.add_node("split", split_question)
    builder.add_node("retrieve", retrieve_sections)
    builder.add_node("answer", answer_question)
    builder.add_edge(START, "split")
    builder.add_edge("split", "retrieve")
    builder.add_edge("retrieve", "answer")
    builder.add_edge("answer", END)
    return builder.compile()
