"""
python ui/app.py

Requires a built index in ./storage/ and documents in ./data/.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
import gradio as gr

load_dotenv()

from retrieval.embedder import configure_embed_model
from retrieval.store import load_index
from generation.generator import configure_llm, build_query_engine, query

STORAGE_DIR = str(Path(__file__).resolve().parent.parent / "storage")

# Initialise models and load index once at startup
configure_embed_model()
configure_llm()

try:
    _index = load_index(STORAGE_DIR)
    _engine = build_query_engine(_index)
    _ready = True
except Exception as e:
    _ready = False
    _startup_error = str(e)


def _chat(message: str, history: list) -> str:
    if not _ready:
        return f"⚠️ Index not available: {_startup_error}\n\nRun `python ingest_pipeline.py` first."

    if not message.strip():
        return "Please enter a question."

    result = query(_engine, message)
    answer = result["answer"]
    sources = result["sources"]

    if sources:
        source_list = "\n".join(f"  • {s}" for s in sorted(sources))
        return f"{answer}\n\n**Sources retrieved:**\n{source_list}"
    return answer


demo = gr.ChatInterface(
    fn=_chat,
    title="RAG Chatbot",
    description=(
        "Ask questions about the documents in your knowledge base. "
        "Answers are grounded in retrieved context and include source citations."
    ),
    examples=[
        "What is the main topic of the documents?",
        "Summarize the key points.",
        "What year was this written?",
    ],
)

if __name__ == "__main__":
    demo.launch(share=False)
