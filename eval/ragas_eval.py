"""
RAGAS end-to-end evaluation.

Runs RAGAS on 50 query-answer examples and reports:
- faithfulness:       are answer claims supported by retrieved context?
- answer_relevancy:   does the answer address the question?
- context_precision:  are retrieved passages ranked well?
- context_recall:     do retrieved passages cover the reference answer?

RAGAS is only used here — not in the core pipeline. It requires an LLM judge
(uses OpenAI gpt-4o-mini by default), so this script needs OPENAI_API_KEY set.

Usage::

    python -m eval.ragas_eval --config config.yaml --n 50
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

logger = logging.getLogger(__name__)


def build_ragas_dataset(pipeline, labeled_pairs: list[dict], n: int) -> "Dataset":
    """
    Run the pipeline on `n` labeled queries and build a HuggingFace Dataset
    in the format RAGAS expects.

    RAGAS schema:
        question:  the query string
        answer:    the generated answer
        contexts:  list of retrieved chunk texts
        ground_truth: the reference answer (we use relevant chunk texts as ground truth)
    """
    from datasets import Dataset

    rows = {"question": [], "answer": [], "contexts": [], "ground_truth": []}

    for pair in labeled_pairs[:n]:
        query = pair["query"]
        try:
            answer = pipeline.query(query)
            contexts = [rc.chunk.text for rc in answer.source_chunks]
            # For ground truth we concatenate relevant chunk texts if available,
            # falling back to the query itself (a weak signal but avoids crashing).
            ground_truth = pair.get("ground_truth_answer", query)
        except Exception as exc:
            logger.warning("Pipeline failed for query '%s': %s", query[:60], exc)
            continue

        rows["question"].append(query)
        rows["answer"].append(answer.answer)
        rows["contexts"].append(contexts)
        rows["ground_truth"].append(ground_truth)

    return Dataset.from_dict(rows)


def main():
    from dotenv import load_dotenv
    load_dotenv()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s — %(message)s")

    parser = argparse.ArgumentParser(description="RAGAS evaluation for RAG pipeline")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--labeled-pairs", default="eval/labeled_pairs.json",
        help="Path to labeled_pairs.json (needs 'ground_truth_answer' field for RAGAS)"
    )
    parser.add_argument("--n", type=int, default=50, help="Number of examples to evaluate")
    parser.add_argument("--output", default="eval/ragas_results.json")
    args = parser.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not set. RAGAS uses an LLM judge.")
        sys.exit(1)

    with open(args.config) as f:
        config = yaml.safe_load(f)

    with open(args.labeled_pairs) as f:
        labeled_pairs = json.load(f)

    # Import after env check so we get cleaner error messages
    from ragas import evaluate
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    from pipeline import RAGPipeline

    pipeline = RAGPipeline(config)

    # Try to load existing index; if not found, ingest
    index_path = "data/embeddings/faiss.index"
    if Path(index_path).exists():
        logger.info("Loading existing index from %s", index_path)
        pipeline.ingest()  # re-chunks and re-embeds but uses cache
    else:
        logger.info("No saved index found — running full ingestion")
        pipeline.ingest()
        pipeline.save_index()

    logger.info("Building RAGAS dataset from %d queries...", min(args.n, len(labeled_pairs)))
    dataset = build_ragas_dataset(pipeline, labeled_pairs, n=args.n)

    if len(dataset) == 0:
        print("No valid examples. Check pipeline and labeled_pairs.json.")
        sys.exit(1)

    logger.info("Running RAGAS evaluation on %d examples...", len(dataset))
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )

    scores = result.to_pandas().mean().to_dict()
    scores = {k: round(float(v), 4) for k, v in scores.items()}
    scores["n_examples"] = len(dataset)

    print("\nRAGAS Results:")
    for metric, value in scores.items():
        print(f"  {metric}: {value}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(scores, f, indent=2)
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
