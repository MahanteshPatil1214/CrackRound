#!/usr/bin/env python3
"""Compare AI evaluator scores with human scores on the calibration dataset.

Usage:
    cd project
    python -m evals.calibration.compare [--dataset PATH] [--output PATH]

Requires a running LLM provider (set LLM_PROVIDER in .env).
Offline mode uses the stub evaluator (scores are deterministic nonsense).

Outputs:
    - Per-criterion MAE (Mean Absolute Error)
    - Per-criterion Pearson correlation (if scipy available)
    - Per-quality-level breakdown (poor/mediocre/good/excellent)
    - Biggest outliers (where AI and human disagree most)
    - Overall agreement summary
    - JSON results file for before/after comparison
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

# Add project root to path so imports work when run as a script.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from agent.contracts import EvaluatorInput, EvaluatorOutput
from agent.real_evaluator import RealEvaluator
from llm.client import get_llm_client
from memory.sqlite_store import SQLiteMemory

DEFAULT_DATASET = Path(__file__).parent / "calibration_v1.json"
DEFAULT_OUTPUT = Path(__file__).parent / "calibration_results.json"


def load_calibration_dataset(path: Path) -> list[dict]:
    """Load the calibration dataset from JSON."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["answers"]


def run_evaluator_on_dataset(
    answers: list[dict],
    evaluator: RealEvaluator,
    delay: float = 8.0,
    max_retries: int = 5,
) -> list[dict]:
    """Run the AI evaluator on each calibration answer.

    Parameters
    ----------
    delay : float
        Seconds to wait between evaluations (Groq free tier needs ~8s).
    max_retries : int
        Extra retries on top of the evaluator's built-in retries.
        Each outer retry waits ``delay * 2^attempt`` seconds.

    Returns a list of dicts with AI scores alongside human scores.
    """
    results: list[dict] = []
    for i, item in enumerate(answers, 1):
        print(f"  Evaluating {i}/{len(answers)}: {item['id']}...", end=" ", flush=True)

        inp = EvaluatorInput(
            question=item["question"],
            answer=item["answer"],
            rubric_type=item["rubric_type"],
            level=item.get("level", "fresher"),
        )

        ai_scores: dict = {}
        error_msg: str | None = None
        for attempt in range(max_retries):
            try:
                output: EvaluatorOutput = evaluator.evaluate(inp)
                ai_scores = dict(output.scores)
                error_msg = None
                break
            except Exception as exc:
                error_msg = str(exc)
                if "429" in error_msg or "Too Many Requests" in error_msg:
                    wait = delay * (2 ** attempt)
                    print(f"\n    Rate limited, waiting {wait:.0f}s (retry {attempt + 1}/{max_retries})...", end=" ", flush=True)
                    time.sleep(wait)
                else:
                    print(f"ERROR: {error_msg}")
                    break
        else:
            if error_msg:
                print(f"FAILED after {max_retries} retries: {error_msg}")

        human_scores = item["human_scores"]

        result = {
            "id": item["id"],
            "quality": item["quality"],
            "rubric_type": item["rubric_type"],
            "topic": item.get("topic", ""),
            "human_scores": human_scores,
            "ai_scores": ai_scores,
            "error": error_msg,
        }

        if ai_scores and not error_msg:
            # Compute per-criterion diffs.
            diffs = {}
            for criterion in human_scores:
                if criterion in ai_scores:
                    diffs[criterion] = ai_scores[criterion] - human_scores[criterion]
            result["diffs"] = diffs
            avg_human = sum(human_scores.values()) / len(human_scores)
            avg_ai = sum(ai_scores[c] for c in human_scores if c in ai_scores) / max(
                len([c for c in human_scores if c in ai_scores]), 1
            )
            result["avg_human"] = round(avg_human, 2)
            result["avg_ai"] = round(avg_ai, 2)
            result["avg_diff"] = round(avg_ai - avg_human, 2)
            print(f"human={avg_human:.1f} ai={avg_ai:.1f} diff={avg_ai - avg_human:+.1f}")
        elif not error_msg:
            print("no scores returned")

        results.append(result)

        # Throttle to avoid rate limits (skip delay after the last item).
        if i < len(answers):
            time.sleep(delay)

    return results


def compute_metrics(results: list[dict]) -> dict[str, Any]:
    """Compute agreement metrics from calibration results."""
    # Filter to successful evaluations.
    valid = [r for r in results if r.get("ai_scores") and not r.get("error")]

    if not valid:
        return {"error": "No valid evaluations to compute metrics"}

    # Collect all criteria across rubric types.
    all_criteria: set[str] = set()
    for r in valid:
        all_criteria.update(r["human_scores"].keys())

    # Per-criterion MAE.
    criterion_mae: dict[str, float] = {}
    criterion_bias: dict[str, float] = {}  # positive = AI too generous
    criterion_pairs: dict[str, list[tuple[float, float]]] = {}

    for criterion in sorted(all_criteria):
        diffs: list[float] = []
        pairs: list[tuple[float, float]] = []
        for r in valid:
            if criterion in r.get("diffs", {}):
                diffs.append(r["diffs"][criterion])
                pairs.append((r["human_scores"][criterion], r["ai_scores"][criterion]))
        if diffs:
            criterion_mae[criterion] = round(sum(abs(d) for d in diffs) / len(diffs), 3)
            criterion_bias[criterion] = round(sum(diffs) / len(diffs), 3)
            criterion_pairs[criterion] = pairs

    # Overall MAE.
    all_diffs = [
        abs(r["diffs"][c])
        for r in valid
        for c in r.get("diffs", {})
    ]
    overall_mae = round(sum(all_diffs) / len(all_diffs), 3) if all_diffs else 0.0

    # Overall bias (positive = AI too generous).
    all_signed_diffs = [
        r["diffs"][c]
        for r in valid
        for c in r.get("diffs", {})
    ]
    overall_bias = round(sum(all_signed_diffs) / len(all_signed_diffs), 3) if all_signed_diffs else 0.0

    # Per-quality-level breakdown.
    quality_breakdown: dict[str, dict[str, float]] = {}
    for quality in ["poor", "mediocre", "good", "excellent"]:
        q_results = [r for r in valid if r["quality"] == quality]
        if q_results:
            q_diffs = [r["avg_diff"] for r in q_results if "avg_diff" in r]
            quality_breakdown[quality] = {
                "count": len(q_results),
                "avg_diff": round(sum(q_diffs) / len(q_diffs), 3) if q_diffs else 0.0,
                "mae": round(sum(abs(d) for d in q_diffs) / len(q_diffs), 3) if q_diffs else 0.0,
            }

    # Pearson correlation per criterion (if scipy available).
    criterion_correlation: dict[str, float] = {}
    try:
        from scipy.stats import pearsonr  # type: ignore[import-untyped]
        for criterion, pairs in criterion_pairs.items():
            if len(pairs) >= 3:
                human_vals = [p[0] for p in pairs]
                ai_vals = [p[1] for p in pairs]
                r, _ = pearsonr(human_vals, ai_vals)
                criterion_correlation[criterion] = round(r, 3)
    except ImportError:
        # Compute manually.
        for criterion, pairs in criterion_pairs.items():
            if len(pairs) >= 3:
                human_vals = [p[0] for p in pairs]
                ai_vals = [p[1] for p in pairs]
                n = len(pairs)
                mean_h = sum(human_vals) / n
                mean_a = sum(ai_vals) / n
                cov = sum((h - mean_h) * (a - mean_a) for h, a in zip(human_vals, ai_vals)) / n
                std_h = math.sqrt(sum((h - mean_h) ** 2 for h in human_vals) / n)
                std_a = math.sqrt(sum((a - mean_a) ** 2 for a in ai_vals) / n)
                if std_h > 0 and std_a > 0:
                    criterion_correlation[criterion] = round(cov / (std_h * std_a), 3)

    # Biggest outliers (top 5 by absolute average diff).
    outliers = sorted(
        [r for r in valid if "avg_diff" in r],
        key=lambda r: abs(r["avg_diff"]),
        reverse=True,
    )[:5]
    biggest_gaps = [
        {
            "id": r["id"],
            "quality": r["quality"],
            "topic": r["topic"],
            "avg_human": r["avg_human"],
            "avg_ai": r["avg_ai"],
            "avg_diff": r["avg_diff"],
            "direction": "AI too generous" if r["avg_diff"] > 0 else "AI too harsh",
        }
        for r in outliers
    ]

    return {
        "total_evaluated": len(valid),
        "total_errors": len(results) - len(valid),
        "overall_mae": overall_mae,
        "overall_bias": overall_bias,
        "bias_direction": (
            "AI too generous" if overall_bias > 0.1
            else "AI too harsh" if overall_bias < -0.1
            else "well calibrated"
        ),
        "criterion_mae": criterion_mae,
        "criterion_bias": criterion_bias,
        "criterion_correlation": criterion_correlation,
        "quality_breakdown": quality_breakdown,
        "biggest_gaps": biggest_gaps,
    }


def print_metrics(metrics: dict[str, Any]) -> None:
    """Print a human-readable summary of calibration metrics."""
    print("\n" + "=" * 60)
    print("  CALIBRATION RESULTS")
    print("=" * 60)

    print(f"\nEvaluated: {metrics['total_evaluated']} / "
          f"{metrics['total_evaluated'] + metrics['total_errors']} answers")
    if metrics["total_errors"]:
        print(f"Errors: {metrics['total_errors']}")

    print(f"\nOverall MAE: {metrics['overall_mae']:.3f}")
    print(f"Overall bias: {metrics['overall_bias']:+.3f} ({metrics['bias_direction']})")

    print("\n--- Per-Criterion MAE ---")
    for criterion, mae in metrics["criterion_mae"].items():
        bias = metrics["criterion_bias"].get(criterion, 0)
        corr = metrics.get("criterion_correlation", {}).get(criterion, "N/A")
        corr_str = f"{corr:.3f}" if isinstance(corr, float) else corr
        print(f"  {criterion:20s}  MAE={mae:.3f}  bias={bias:+.3f}  r={corr_str}")

    print("\n--- Per-Quality-Level ---")
    for quality, stats in metrics.get("quality_breakdown", {}).items():
        print(f"  {quality:12s}  n={stats['count']:2d}  "
              f"avg_diff={stats['avg_diff']:+.3f}  MAE={stats['mae']:.3f}")

    if metrics.get("biggest_gaps"):
        print("\n--- Biggest Gaps (top 5) ---")
        for gap in metrics["biggest_gaps"]:
            print(f"  {gap['id']:25s}  human={gap['avg_human']:.1f}  "
                  f"ai={gap['avg_ai']:.1f}  diff={gap['avg_diff']:+.1f}  "
                  f"({gap['direction']})")

    print(f"\n{'=' * 60}")


def save_results(
    results: list[dict],
    metrics: dict[str, Any],
    output_path: Path,
    label: str = "baseline",
) -> None:
    """Save calibration results to a JSON file for before/after comparison."""
    output = {
        "label": label,
        "metrics": metrics,
        "per_answer": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {output_path}")


def compare_runs(before_path: Path, after_path: Path) -> None:
    """Compare before and after calibration runs and print the diff."""
    with open(before_path, encoding="utf-8") as f:
        before = json.load(f)
    with open(after_path, encoding="utf-8") as f:
        after = json.load(f)

    bm = before["metrics"]
    am = after["metrics"]

    print("\n" + "=" * 60)
    print("  BEFORE / AFTER COMPARISON")
    print("=" * 60)
    print(f"\nBefore: {before.get('label', 'unknown')}")
    print(f"After:  {after.get('label', 'unknown')}")

    print(f"\nOverall MAE:  {bm['overall_mae']:.3f} -> {am['overall_mae']:.3f} "
          f"({am['overall_mae'] - bm['overall_mae']:+.3f})")
    print(f"Overall bias: {bm['overall_bias']:+.3f} -> {am['overall_bias']:+.3f} "
          f"({am['overall_bias'] - bm['overall_bias']:+.3f})")

    print("\n--- Per-Criterion MAE ---")
    all_criteria = set(bm.get("criterion_mae", {})) | set(am.get("criterion_mae", {}))
    for criterion in sorted(all_criteria):
        b_mae = bm.get("criterion_mae", {}).get(criterion, "N/A")
        a_mae = am.get("criterion_mae", {}).get(criterion, "N/A")
        if isinstance(b_mae, (int, float)) and isinstance(a_mae, (int, float)):
            diff = a_mae - b_mae
            print(f"  {criterion:20s}  {b_mae:.3f} -> {a_mae:.3f} ({diff:+.3f})")
        else:
            print(f"  {criterion:20s}  {b_mae} -> {a_mae}")

    print("\n--- Per-Quality-Level ---")
    for quality in ["poor", "mediocre", "good", "excellent"]:
        b_stats = bm.get("quality_breakdown", {}).get(quality, {})
        a_stats = am.get("quality_breakdown", {}).get(quality, {})
        b_mae = b_stats.get("mae", "N/A")
        a_mae = a_stats.get("mae", "N/A")
        if isinstance(b_mae, (int, float)) and isinstance(a_mae, (int, float)):
            print(f"  {quality:12s}  MAE: {b_mae:.3f} -> {a_mae:.3f} ({a_mae - b_mae:+.3f})")

    print(f"\n{'=' * 60}")


def main(argv: list[str] | None = None) -> None:
    """Run the calibration comparison."""
    parser = argparse.ArgumentParser(description="Compare AI evaluator with human scores.")
    parser.add_argument(
        "--dataset", type=Path, default=DEFAULT_DATASET,
        help="Path to calibration dataset JSON",
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT,
        help="Path to save results JSON",
    )
    parser.add_argument(
        "--label", default="baseline",
        help="Label for this run (e.g. 'baseline', 'after_fix_v1')",
    )
    parser.add_argument(
        "--compare", type=Path, default=None,
        help="Path to a previous results JSON to compare against",
    )
    parser.add_argument(
        "--delay", type=float, default=8.0,
        help="Seconds between API calls (Groq free tier needs ~8s, default: 8)",
    )
    args = parser.parse_args(argv)

    if args.compare:
        compare_runs(args.compare, args.output)
        return

    print(f"Loading calibration dataset: {args.dataset}")
    answers = load_calibration_dataset(args.dataset)
    print(f"Loaded {len(answers)} calibration answers")
    print(f"Delay between calls: {args.delay}s (use --delay to adjust)")

    print("\nInitialising evaluator...")
    llm = get_llm_client()
    # Use in-memory DB for calibration (no persistence needed).
    memory = SQLiteMemory(":memory:")
    memory.create_session("calibration", "calibration_user", "backend", "fresher", "medium")
    evaluator = RealEvaluator(llm=llm, memory=memory, session_id="calibration")

    print("\nRunning AI evaluator on all answers...")
    results = run_evaluator_on_dataset(answers, evaluator, delay=args.delay)

    print("\nComputing metrics...")
    metrics = compute_metrics(results)
    print_metrics(metrics)
    save_results(results, metrics, args.output, label=args.label)

    if args.compare:
        compare_runs(args.compare, args.output)


if __name__ == "__main__":
    main()
