"""RAGAS 0.4 collections API; score saved runs without generating answers again."""
import argparse
import asyncio
import json
import math
import statistics
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv

from evals.build_golden_dataset import dataset_hash


def load_run(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = data["rows"] if isinstance(data, dict) else data
    digest = dataset_hash(rows)
    if isinstance(data, dict) and data.get("dataset_hash", digest) != digest:
        raise ValueError("Run questions/references do not match its dataset hash")
    return rows, digest


def summarize(rows):
    summary = {"samples": len(rows), "pipeline_failures": sum(bool(r.get("error")) for r in rows)}
    for group in ("scores", "timings", "usage"):
        keys = {k for r in rows for k in r.get(group, {})}
        summary[group] = {}
        for key in sorted(keys):
            values = [r[group][key] for r in rows if isinstance(r.get(group, {}).get(key), (int, float))
                      and math.isfinite(r[group][key])]
            if values:
                ordered = sorted(values)
                summary[group][key] = {"mean": statistics.mean(values), "count": len(values),
                    "p50": statistics.median(values), "p95": ordered[math.ceil(len(values) * .95) - 1]}
    summary["metric_failures"] = sum(len(r.get("metric_errors", {})) for r in rows)
    return summary


async def score_run(path, output, retry_failed=False):
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.embeddings import OpenAIEmbeddings
    from ragas.metrics.collections import (Faithfulness, AnswerRelevancy,
        ContextPrecision, ContextRecall, FactualCorrectness)
    rows, digest = load_run(path)
    started = perf_counter()
    judge_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "embedding_tokens": 0}
    previous_seconds = 0
    if retry_failed:
        scored, previous_hash = load_run(output)
        if digest != previous_hash:
            raise ValueError("Cannot retry scores from a different dataset")
        previous = json.loads(Path(output).read_text(encoding="utf-8"))
        if previous.get("evaluation_model") != "gpt-4o-mini":
            raise ValueError("Cannot mix evaluation models")
        rows = scored
        judge_usage.update(previous.get("judge_usage", {}))
        previous_seconds = previous.get("evaluation_seconds", 0)

    # Count the evaluator's actual API usage separately from application tokens.
    import httpx
    async def record_usage(response):
        if response.status_code != 200:
            return
        await response.aread()
        usage = response.json().get("usage", {})
        if response.request.url.path.endswith("/embeddings"):
            judge_usage["embedding_tokens"] += usage.get("total_tokens", 0)
        else:
            for target, source in [("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens"), ("total_tokens", "total_tokens")]:
                judge_usage[target] += usage.get(source, 0)

    async with httpx.AsyncClient(event_hooks={"response": [record_usage]}) as http:
        async with AsyncOpenAI(timeout=45, max_retries=1, http_client=http) as client:
            llm = llm_factory("gpt-4o-mini", client=client, temperature=0, max_retries=1, max_tokens=4096)
            embeddings = OpenAIEmbeddings(model="text-embedding-3-small", client=client)
            metrics = [Faithfulness(llm=llm), AnswerRelevancy(llm=llm, embeddings=embeddings),
                       ContextPrecision(llm=llm), ContextRecall(llm=llm), FactualCorrectness(llm=llm)]
            for i, row in enumerate(rows):
                if not retry_failed:
                    row["scores"], row["metric_errors"] = {}, {}
                row.setdefault("scores", {})
                row.setdefault("metric_errors", {})
                if row.get("error") or not row.get("answer"):
                    continue
                inputs = {"user_input": row["question"], "response": row["answer"],
                          "reference": row.get("ground_truth", ""),
                          "retrieved_contexts": row.get("retrieved_contexts", row.get("contexts", []))}
                import inspect
                async def score_metric(metric):
                    if retry_failed and row["scores"].get(metric.name) is not None:
                        return
                    fields = inspect.signature(metric.ascore).parameters
                    if "reference" in fields and not inputs["reference"]:
                        return
                    try:
                        result = await metric.ascore(**{k: inputs[k] for k in fields})
                        value = float(result.value)
                        if not math.isfinite(value):
                            raise ValueError("Non-finite metric result")
                        row["scores"][metric.name] = value
                        row["metric_errors"].pop(metric.name, None)
                    except Exception as exc:
                        row["metric_errors"][metric.name] = type(exc).__name__
                # Five independent metrics, one sample at a time: bounded concurrency.
                await asyncio.gather(*(score_metric(metric) for metric in metrics))
                result = {"dataset_hash": digest, "evaluation_model": "gpt-4o-mini",
                    "embedding_model": "text-embedding-3-small", "judge_usage": dict(judge_usage),
                    "evaluation_seconds": previous_seconds + perf_counter() - started, "summary": summarize(rows), "rows": rows}
                Path(output).parent.mkdir(parents=True, exist_ok=True)
                Path(output).write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
                print(f"Scored {i + 1}/{len(rows)}", flush=True)
    result = {"dataset_hash": digest, "evaluation_model": "gpt-4o-mini",
              "embedding_model": "text-embedding-3-small",
              "judge_usage": judge_usage, "evaluation_seconds": previous_seconds + perf_counter() - started,
              "summary": summarize(rows), "rows": rows}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result


def compare(before, after):
    left, ld = load_run(before)
    right, rd = load_run(after)
    if ld != rd:
        raise ValueError("Comparison requires identical questions, references and order")
    return {"dataset_hash": ld, "before": summarize(left), "after": summarize(right)}


def main():
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="evals/golden_dataset_ragas_ready.json")
    parser.add_argument("--output", default="evals/results/scored.json")
    parser.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    parser.add_argument("--retry-failed", action="store_true",
                        help="Reuse valid saved scores and retry only missing/failed metrics")
    args = parser.parse_args()
    if args.compare:
        print(json.dumps(compare(*args.compare), indent=2))
    else:
        result = asyncio.run(score_run(args.input, args.output, args.retry_failed))
        print(json.dumps(result["summary"], indent=2))
        if result["summary"]["pipeline_failures"] or result["summary"]["metric_failures"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
