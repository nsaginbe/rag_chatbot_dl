from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.prompts import PromptTemplate
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.llms.openai import OpenAI

from retrieval.store import TOP_K


SYSTEM_PROMPT = (
    "You are a precise research assistant. You have access to retrieved document "
    "excerpts provided below as context.\n\n"
    "Rules you MUST follow:\n"
    "1. Answer ONLY using information present in the provided context. Do not use "
    "any external knowledge or make assumptions beyond what the context states.\n"
    "2. For EVERY factual claim in your answer, cite the source document by name "
    "using the format [Source: <filename>].\n"
    "3. If the answer to the question cannot be found in the provided context, "
    "respond ONLY with: "
    "'I cannot find this in the provided documents.'\n"
    "4. Do not hallucinate, speculate, or fabricate any information.\n"
)

QA_PROMPT_TEMPLATE = PromptTemplate(
    "Context from retrieved documents:\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n\n"
    "Question: {query_str}\n\n"
    "Answer (cite sources using [Source: <filename>] for every factual claim):"
)


def configure_llm() -> None:

    Settings.llm = OpenAI(
        model="gpt-4o-mini",
        system_prompt=SYSTEM_PROMPT,
        temperature=0.0,
    )


def build_query_engine(index: VectorStoreIndex) -> RetrieverQueryEngine:

    retriever = index.as_retriever(similarity_top_k=TOP_K)
    synthesizer = get_response_synthesizer(
        response_mode="compact",
        text_qa_template=QA_PROMPT_TEMPLATE,
    )
    return RetrieverQueryEngine(
        retriever=retriever,
        response_synthesizer=synthesizer,
    )


def query(engine: RetrieverQueryEngine, question: str) -> dict:

    response = engine.query(question)
    sources = list({
        node.metadata.get("source", "unknown")
        for node in response.source_nodes
    })
    return {
        "answer": str(response),
        "sources": sources,
    }
