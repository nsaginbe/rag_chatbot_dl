"""
Evaluation module for the RAG pipeline.

Metrics:
  - Retrieval precision@5: fraction of top-5 retrieved chunks from the correct source.
  - RAGAS faithfulness: is the answer grounded in the retrieved context?
  - RAGAS answer_relevancy: how relevant is the answer to the question?
  - RAGAS context_precision: are the retrieved chunks relevant to the question?

Experiment log: tracks component changes and their effect on metrics.
"""

import csv
from pathlib import Path
from typing import Any, Dict, List

from datasets import Dataset
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import answer_relevancy, context_precision, faithfulness

from retrieval.store import retrieve


def _get_ragas_llm() -> LangchainLLMWrapper: # type: ignore

    return LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", temperature=0))


def _get_ragas_embeddings() -> LangchainEmbeddingsWrapper: # type: ignore

    return LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(model="text-embedding-3-small")
    )


def evaluate_retrieval_precision(
    index,
    qa_pairs: List[Dict],
    top_k: int = 5,
) -> float:

    precisions = []
    for pair in qa_pairs:
        nodes = retrieve(index, pair["question"])
        retrieved_sources = [n.metadata.get("source", "") for n in nodes]
        relevant = sum(
            1 for s in retrieved_sources if s == pair["ground_truth_source"]
        )
        precisions.append(relevant / min(top_k, len(retrieved_sources)) if retrieved_sources else 0.0)

    mean_precision = sum(precisions) / len(precisions) if precisions else 0.0
    print(f"Retrieval precision@{top_k}: {mean_precision:.4f}")
    return mean_precision


def evaluate_ragas(
    questions: List[str],
    answers: List[str],
    contexts: List[List[str]],
    ground_truths: List[str],
) -> Dict[str, float]:

    ragas_llm = _get_ragas_llm()
    ragas_embeddings = _get_ragas_embeddings()

    # Bind explicit LLM and embeddings to each metric
    metrics = [faithfulness, answer_relevancy, context_precision]
    for metric in metrics:
        metric.llm = ragas_llm
        if hasattr(metric, "embeddings"):
            metric.embeddings = ragas_embeddings

    dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=ragas_llm,
        embeddings=ragas_embeddings,
        batch_size=4,           # run 4 samples in parallel
        raise_exceptions=False, # skip failed samples, don't abort entire eval
    )

    def _to_float(val) -> float:
        if isinstance(val, list):
            valid = [v for v in val if v is not None]
            return round(sum(valid) / len(valid), 4) if valid else 0.0
        return round(float(val), 4)

    scores = {
        "faithfulness": _to_float(result["faithfulness"]),
        "answer_relevancy": _to_float(result["answer_relevancy"]),
        "context_precision": _to_float(result["context_precision"]),
    }

    print("RAGAS scores:", scores)
    return scores


def run_experiment(
    description: str,
    component: str,
    param_before: Any,
    param_after: Any,
    metric_name: str,
    metric_before: float,
    metric_after: float,
    observation: str,
) -> Dict:

    return {
        "description": description,
        "component": component,
        "param_before": str(param_before),
        "param_after": str(param_after),
        "metric": metric_name,
        "metric_before": round(metric_before, 4),
        "metric_after": round(metric_after, 4),
        "observation": observation,
    }


def save_experiment_log(experiments: List[Dict], output_path: str) -> None:

    if not experiments:
        return

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "description", "component", "param_before", "param_after",
        "metric", "metric_before", "metric_after", "observation",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(experiments)

    print(f"Experiment log saved to: {output_path}")
