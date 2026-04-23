"""
FAISS vector store using LlamaIndex.

Each node stored contains:
  - chunk text (via node.text)
  - source document metadata (source, title, date, file_path, chunk_index)
  - chunk index within source document

Retrieval uses cosine similarity (IndexFlatIP on normalized vectors).
"""

from typing import List

import faiss
from llama_index.core import (
    Document,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.schema import NodeWithScore
from llama_index.vector_stores.faiss import FaissVectorStore

from retrieval.embedder import EMBEDDING_DIMENSION

TOP_K = 5


def build_index(documents: List[Document], storage_dir: str) -> VectorStoreIndex:

    faiss_index = faiss.IndexFlatIP(EMBEDDING_DIMENSION)
    vector_store = FaissVectorStore(faiss_index=faiss_index)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        show_progress=True,
    )
    save_index(index, storage_dir)
    return index


def save_index(index: VectorStoreIndex, storage_dir: str) -> None:
    
    index.storage_context.persist(persist_dir=storage_dir)
    print(f"Index saved to: {storage_dir}")


def load_index(storage_dir: str) -> VectorStoreIndex:

    vector_store = FaissVectorStore.from_persist_dir(storage_dir)
    storage_context = StorageContext.from_defaults(
        vector_store=vector_store,
        persist_dir=storage_dir,
    )
    index = load_index_from_storage(storage_context=storage_context)
    print(f"Index loaded from: {storage_dir}")
    return index


def retrieve(index: VectorStoreIndex, query: str) -> List[NodeWithScore]:

    retriever = index.as_retriever(similarity_top_k=TOP_K)
    return retriever.retrieve(query)
