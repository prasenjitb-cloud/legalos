import os
import json
import argparse
import langchain_ollama

import chatbot.legalos_rag.runRag
import chatbot.legalos_rag.workflow
import pathlib
import chatbot.legalos_rag
import chatbot.legalos_rag.retrieval.retriever as retriever
import chatbot.legalos_rag.sources.acts

# -------------------- SINGLE RAG INVOCATION --------------------

def run_rag(
    query: str,
    db_path: str,
    prompt_template: str,
    slm,
    rag_graph=None,
) -> tuple:
    """
    Perform one RAG run: retrieve relevant chunks, generate answer, and return result.

    Retrieves top-k document chunks from the vector database for the given query,
    runs the RAG invoker (generate + parse), and returns the structured result,
    the retrieved chunks, the final prompt used, and the rewritten query variants.

    Args:
        query: The user's legal question.
        db_path: Path to the Qdrant vector database.
        prompt_template: Full prompt template string for the RAG invoker.
        slm: Small Language Model instance.
        rag_graph: Optional precompiled workflow to reuse across calls.

    Returns:
        (result, retrieved_chunks, final_prompt, queries) when chunks were found.
        (None, [], None, queries) when no relevant chunks were retrieved.
    """

    # Direct callers may pass a graph that is already compiled.
    graph = rag_graph or chatbot.legalos_rag.workflow.build_rag_graph(
        db_path=str(db_path),
        prompt_template=prompt_template,
        slm=slm,
    )
    state = graph.invoke({"query": query})
    retrieved_chunks = state.get("retrieved_chunks", "")
    return (
        state.get("result"),
        retrieved_chunks if retrieved_chunks else [],
        state.get("final_prompt"),
        state.get("rewritten_queries", [query]),
    )


# -------------------- INTERACTIVE QUESTIONING --------------------

def run_rag_loop(
    db_path: str,
    prompt_template: str,
    model_name: str,
    logfile: str,
    exclude_model_name: bool,
    exclude_prompt: bool,
    slm,
) -> None:
    """
    Run the interactive legal Q&A session: prompt for questions, invoke RAG, log, and print.

    Enters a loop that repeatedly asks for a legal question, runs a single RAG
    invocation via run_rag(), logs the run to the configured JSONL file, and
    displays the answer and citations. Handles exit commands and empty input.

    The graph is compiled once before entering the loop.
    """

    # Reuse one graph for the full interactive session.
    graph = chatbot.legalos_rag.workflow.build_rag_graph(
        db_path=str(db_path),
        prompt_template=prompt_template,
        slm=slm,
    )

    while True:
        query = input("\nAsk a legal question (type 'exit' to quit): ").strip()

        # Check for exit commands
        if query.lower() in {"exit", "quit", "q"}:
            print("Exiting.")
            break

        if not query:
            print("Empty question. Try again.")
            continue

        result, _, final_prompt, _ = run_rag(
            query,
            db_path,
            prompt_template,
            slm,
            rag_graph=graph,
        )

        if result is None:
            print("\nAnswer:\n Not found in the documents")
            continue

        # Log the query, prompt, and response to JSONL file
        chatbot.legalos_rag.runRag.log_rag_run(
            query=query,
            final_prompt=final_prompt,
            output=result.model_dump(),
            model=model_name,
            log_file=logfile,
            exclude_model_name=exclude_model_name,
            exclude_prompt=exclude_prompt,
        )

        # Display results to user
        if not result.answer_found:
            print("Not found in the documents.")
        else:
            print("SLM Response:")
            print(result.explanation)
            for c in result.citations:
                print(c.page, c.quote)


def _agentic_steps(state: dict) -> dict:
    """
    Return what each agentic step produced, with sections shown by ID.
    """

    answers = []
    for ask, answer in zip(state["asks"], state["answers"]):
        answers.append({
            "ask": ask,
            "selected": [item["source_id"] for item in answer["sections"]],
            "lead": answer["lead"],
            "kept": [{"text": item["text"], "quote": item["quote"],
                      "section": item["section"]["source_id"]} for item in answer["sentences"]],
            "dropped": answer["dropped"],
        })
    return {
        "parts": state["parts"],
        "searches": state["searches"],
        "evidence": [item["source_id"] for item in state["evidence"]],
        "asks": state["asks"],
        "answers": answers,
        "reply": state["reply"],
    }


def run_agentic_loop(config: dict) -> None:
    """
    Run the interactive session with the agentic split -> retrieve -> answer graph.
    """

    # Phase one (split, rewrite) and phase two (asks, select, write) models.
    phase_one = langchain_ollama.ChatOllama(
        model=config["model"]["model_name"], temperature=0, options={"seed": 0}
    )
    answer_model = langchain_ollama.ChatOllama(
        model=config["answer_model"], temperature=0, options={"seed": 0}
    )
    # Load the Acts and the vector database once for the whole session.
    acts = chatbot.legalos_rag.sources.acts.load_acts(config)
    vectorstore = retriever.open_vectorstore(config["vectordbpath"])
    graph = chatbot.legalos_rag.workflow.build_agentic_graph(
        acts, vectorstore, phase_one, answer_model, config["prompts"]
    )

    while True:
        query = input("\nAsk a legal question (type 'exit' to quit): ").strip()

        # Check for exit commands
        if query.lower() in {"exit", "quit", "q"}:
            print("Exiting.")
            break

        if not query:
            print("Empty question. Try again.")
            continue

        state = graph.invoke({"query": query})
        print(state["reply"])

        # Log every step of the run as one JSON line, like the original loop.
        chatbot.legalos_rag.runRag.log_rag_run(
            query=query,
            final_prompt=None,
            output=_agentic_steps(state),
            model=f"{config['model']['model_name']} + {config['answer_model']}",
            log_file=pathlib.Path(config["logging"]["logfile"]),
            exclude_model_name=config["logging"]["exclude_model_name"],
            exclude_prompt=config["logging"]["exclude_prompt"],
        )


# -------------------- ENTRY POINT --------------------
def main():
    """
    Parse configuration from a JSON config file and start the RAG loop.
    """

    parser = argparse.ArgumentParser(
        description="Run Legalos RAG system (config-only)"
    )
    parser.add_argument(
        "--config",
        required=True,
        type=str,
        help="Path to JSON config file with vectordbpath and template",
    )

    args = parser.parse_args()

    # Resolve config file path to absolute path
    config_path = pathlib.Path(args.config).resolve()

    if not config_path.is_file():
        raise ValueError(f"Config file does not exist: {config_path}")

    # Load configuration from JSON file
    with config_path.open("r", encoding="utf-8") as f:
        config: dict = json.load(f)

    # The agentic config has a second model for writing answers.
    if "answer_model" in config:
        run_agentic_loop(config)
        return

    # Validate config and initialize SLM (returns 5 values)
    db_path, prompt_template, slm, model_name, logging = chatbot.legalos_rag.ensure_requirements(config)

    # -------------------- RUN --------------------
    # Kick off the interactive RAG loop with resolved configuration.
    run_rag_loop(
        db_path=db_path,
        prompt_template=prompt_template["text"],
        slm=slm,
        model_name=model_name,
        logfile=logging.logfile,
        exclude_model_name=logging.exclude_model_name,
        exclude_prompt=logging.exclude_prompt,
    )


if __name__ == "__main__":
    main()
