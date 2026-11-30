"""Serve the agentic chatbot over HTTP with a one-page chat interface."""

import argparse
import json
import pathlib
import threading

import flask
import langchain_ollama

import chatbot.legalos_rag.retrieval.retriever as retriever
import chatbot.legalos_rag.sources.acts
import chatbot.legalos_rag.workflow


# One page: a question box, a button and the reply.
_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LegalOS</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 760px; margin: 40px auto; padding: 0 16px; color: #1f2937; }
  textarea { width: 100%; height: 90px; font: inherit; padding: 8px; box-sizing: border-box; }
  button { margin-top: 8px; padding: 8px 18px; font: inherit; cursor: pointer; }
  #reply { white-space: pre-wrap; margin-top: 20px; padding: 12px; background: #f3f4f6; border-radius: 6px; }
  .note { color: #6b7280; font-size: 14px; }
</style>
</head>
<body>
<h2>LegalOS</h2>
<p class="note">Ask a question about the POSH, Hindu Marriage, Juvenile Justice, CGST or Consumer Protection Act. An answer takes about two minutes.</p>
<textarea id="question" placeholder="Type your legal question"></textarea>
<button id="ask">Ask</button>
<div id="reply" hidden></div>
<script>
  const button = document.getElementById("ask");
  const reply = document.getElementById("reply");
  button.onclick = async () => {
    const message = document.getElementById("question").value.trim();
    if (!message) return;
    button.disabled = true;
    reply.hidden = false;
    reply.textContent = "Working on it...";
    try {
      const response = await fetch("/chat", {method: "POST", headers: {"Content-Type": "application/json"},
                                              body: JSON.stringify({message})});
      const data = await response.json();
      reply.textContent = data.reply || data.error;
    } catch (error) {
      reply.textContent = "Request failed: " + error;
    }
    button.disabled = false;
  };
</script>
</body>
</html>
"""


def create_app(config: dict) -> flask.Flask:
    """Build the graph once and return the Flask app that serves it.

    Args:
        config: Agentic configuration (same file as chatbot.main).

    Returns:
        flask.Flask: App with the chat page and the /chat endpoint.
    """
    # Same models, Acts and vector database as the terminal chatbot.
    phase_one = langchain_ollama.ChatOllama(
        model=config["model"]["model_name"], temperature=0, options={"seed": 0}
    )
    answer_model = langchain_ollama.ChatOllama(
        model=config["answer_model"], temperature=0, options={"seed": 0}
    )
    acts = chatbot.legalos_rag.sources.acts.load_acts(config)
    vectorstore = retriever.open_vectorstore(config["vectordbpath"])
    graph = chatbot.legalos_rag.workflow.build_agentic_graph(
        acts, vectorstore, phase_one, answer_model, config["prompts"]
    )
    # The local models and vector database handle one question at a time.
    lock = threading.Lock()
    app = flask.Flask(__name__)

    @app.get("/")
    def page():
        return _PAGE

    @app.post("/chat")
    def chat():
        message = (flask.request.get_json(silent=True) or {}).get("message", "").strip()
        if not message:
            return flask.jsonify({"error": "Empty question"}), 400
        with lock:
            reply = graph.invoke({"query": message})["reply"]
        return flask.jsonify({"reply": reply})

    return app


def main() -> None:
    """Start the server (port 5000 unless --port is given)."""
    parser = argparse.ArgumentParser(description="Serve the LegalOS chatbot over HTTP")
    parser.add_argument("--config", required=True, help="Path to the agentic JSON config")
    parser.add_argument("--port", type=int, default=5000, help="Port to listen on")
    args = parser.parse_args()
    config = json.loads(pathlib.Path(args.config).read_text(encoding="utf-8"))
    # Threads keep the page responsive; the lock still answers one question at a time.
    create_app(config).run(host="0.0.0.0", port=args.port, threaded=True)


if __name__ == "__main__":
    main()
