"""
Embedding model configuration using LlamaIndex Settings.

Model: text-embedding-3-small (spec requirement)
Dimensions: 1536
"""

from llama_index.core import Settings
from llama_index.embeddings.openai import OpenAIEmbedding

EMBEDDING_DIMENSION = 1536


def configure_embed_model() -> None:

    Settings.embed_model = OpenAIEmbedding(
        model="text-embedding-3-small",
        dimensions=EMBEDDING_DIMENSION,
    )
