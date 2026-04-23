"""
Text chunking strategies for RAG ingestion.

Strategy A: Fixed-size chunking with overlap (CharacterTextSplitter).
Strategy B: Recursive/sentence-aware chunking (RecursiveCharacterTextSplitter).

Spec constraints:
  - Minimum chunk size: 100 tokens (~400 chars)
  - Maximum chunk size: 512 tokens (~2048 chars)
  - Overlap: 10–25% of chunk size
"""

from enum import Enum
from typing import List

from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
)
from llama_index.core import Document


# ~4 chars per token is a standard approximation for English text
CHARS_PER_TOKEN = 4

# Chunk sizes in characters (spec: 100–512 tokens)
CHUNK_SIZE_CHARS = 512 * CHARS_PER_TOKEN       # 2048 chars ≈ 512 tokens
CHUNK_OVERLAP_CHARS = 128 * CHARS_PER_TOKEN    # ~128 tokens ≈ 25% overlap


class ChunkStrategy(str, Enum):
    FIXED = "fixed"
    RECURSIVE = "recursive"


def chunk_documents(
    documents: List[Document],
    strategy: ChunkStrategy = ChunkStrategy.RECURSIVE,
) -> List[Document]:

    if strategy == ChunkStrategy.FIXED:
        splitter = CharacterTextSplitter(
            separator="\n\n",
            chunk_size=CHUNK_SIZE_CHARS,
            chunk_overlap=CHUNK_OVERLAP_CHARS,
            length_function=len,
        )
    else:
        splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
            chunk_size=CHUNK_SIZE_CHARS,
            chunk_overlap=CHUNK_OVERLAP_CHARS,
            length_function=len,
        )

    chunked_documents = []
    for doc in documents:
        texts = splitter.split_text(doc.text)
        for chunk_index, text in enumerate(texts):
            if len(text.strip()) < 100 * CHARS_PER_TOKEN:
                # Drop chunks below minimum token size
                continue
            metadata = {
                **doc.metadata,
                "chunk_index": chunk_index,
                "strategy": strategy.value,
            }
            chunked_documents.append(Document(text=text, metadata=metadata))

    print(
        f"Chunked {len(documents)} document(s) → {len(chunked_documents)} chunks "
        f"(strategy={strategy.value})"
    )
    return chunked_documents
