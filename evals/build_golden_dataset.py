"""Collect new answers without changing the frozen questions or references."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from dotenv import load_dotenv


def dataset_hash(rows):
    pairs = [(r["question"], r.get("ground_truth", "")) for r in rows]
    return hashlib.sha256(json.dumps(pairs, ensure_ascii=True).encode()).hexdigest()


def build_golden_dataset(dataset, output, top_k=6, request_interval=0):
    from pipeline import RAGPipeline
    rows = json.loads(Path(dataset).read_text(encoding="utf-8"))
    pipeline = RAGPipeline()
    digest = dataset_hash(rows)
    results = []
    for i, row in enumerate(rows):
        started = time.perf_counter()
        retrieved = None
        sample = {"question": row["question"], "ground_truth": row.get("ground_truth", "")}
        try:
            retrieved = pipeline.run(row["question"], top_k=top_k)
            generation_start = time.perf_counter()
            answer = pipeline.llm.generate_response(row["question"], retrieved["chunks"])
            sample.update(answer)
            sample["retrieved_contexts"] = [c["text"] for c in retrieved["chunks"]]
            sample["timings"] = {**retrieved["timings"],
                "generation_seconds": time.perf_counter() - generation_start,
                "end_to_end_seconds": time.perf_counter() - started}
        except Exception as exc:
            sample["error"] = {"type": type(exc).__name__, "status": getattr(exc, "status_code", None)}
            sample["timings"] = {"end_to_end_seconds": time.perf_counter() - started}
            if retrieved is not None:
                sample["retrieved_contexts"] = [c["text"] for c in retrieved["chunks"]]
                sample["timings"].update(retrieved["timings"])
                sample["timings"]["generation_seconds"] = time.perf_counter() - generation_start
        results.append(sample)
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(json.dumps({"dataset_hash": digest, "top_k": top_k,
            "rows": results}, indent=2, ensure_ascii=True), encoding="utf-8")
        print(f"{i + 1}/{len(rows)} {'failed' if 'error' in sample else 'complete'}", flush=True)
        delay = request_interval - (time.perf_counter() - started)
        if delay > 0 and i < len(rows) - 1:
            time.sleep(delay)
    pipeline.search.client.close()
    return results


if __name__ == "__main__":
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="evals/golden_dataset_ragas_ready.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--request-interval", type=float, default=0,
                        help="Minimum seconds between samples, outside measured query latency")
    args = parser.parse_args()
    results = build_golden_dataset(args.dataset, args.output, args.top_k, args.request_interval)
    if any(row.get("error") for row in results):
        raise SystemExit(1)
