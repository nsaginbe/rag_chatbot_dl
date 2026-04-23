"""
Ingestion pipeline entry point.

Loads documents from ./data/, chunks them with both strategies,
builds a FAISS index with the recursive strategy (best retrieval quality),
and persists it to ./storage/.

Usage:
    python ingest_pipeline.py [--strategy fixed|recursive]
"""

import argparse
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from ingest.loaders import load_documents
from ingest.chunker import chunk_documents, ChunkStrategy
from retrieval.embedder import configure_embed_model
from retrieval.store import build_index

DATA_DIR = str(Path(__file__).resolve().parent / "data")
STORAGE_DIR = str(Path(__file__).resolve().parent / "storage")


def main(strategy: ChunkStrategy) -> None:
    print("=" * 60)
    print("RAG Ingestion Pipeline")
    print("=" * 60)

    print(f"\n[1/3] Loading documents from: {DATA_DIR}")
    documents = load_documents(DATA_DIR)

    print(f"\n[2/3] Chunking documents (strategy={strategy.value})")
    chunks = chunk_documents(documents, strategy=strategy)

    print(f"\n[3/3] Building FAISS index → {STORAGE_DIR}")
    configure_embed_model()
    build_index(chunks, STORAGE_DIR)

    print("\n✓ Ingestion complete. Run `python ui/app.py` to start the chatbot.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG ingestion pipeline")
    parser.add_argument(
        "--strategy",
        choices=["fixed", "recursive"],
        default="recursive",
        help="Chunking strategy to use (default: recursive)",
    )
    args = parser.parse_args()
    main(ChunkStrategy(args.strategy))
