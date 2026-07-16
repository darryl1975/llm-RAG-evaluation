"""Step 6: scan rag_evaluation_results.csv for systemic failure patterns
(as opposed to isolated one-off misses) and print a report to the console.
"""

import pandas as pd

import config

METRICS = ["context_recall", "faithfulness", "answer_relevancy", "correctness"]

DIAGNOSIS = {
    "context_recall": "retrieval gap - relevant context wasn't retrieved",
    "faithfulness": "possible hallucination - answer isn't grounded in context",
    "answer_relevancy": "off-topic / non-responsive answer",
    "correctness": "answer disagrees with the reference/ground truth",
}


def analyze(threshold: float = config.FAILURE_THRESHOLD, top_n: int = 5) -> pd.DataFrame:
    df = pd.read_csv(config.EVAL_RESULTS_CSV)
    missing = [m for m in METRICS if m not in df.columns]
    if missing:
        raise ValueError(f"Results file is missing expected metric columns: {missing}")

    print("=" * 72)
    print("RAG EVALUATION SUMMARY")
    print("=" * 72)
    print(f"{len(df)} questions evaluated | failure threshold = {threshold}\n")
    for metric in METRICS:
        below = (df[metric] < threshold).sum()
        print(
            f"  {metric:16s} avg={df[metric].mean():.3f}  min={df[metric].min():.3f}  "
            f"below threshold: {below}/{len(df)} ({below / len(df):.0%})"
        )

    df["n_failed_metrics"] = (df[METRICS] < threshold).sum(axis=1)

    print("\n" + "=" * 72)
    print("SYSTEMIC FAILURE ANALYSIS")
    print("=" * 72)

    compound = df[df["n_failed_metrics"] >= 2].sort_values("n_failed_metrics", ascending=False)
    print(
        f"\n{len(compound)} question(s) failed 2+ metrics at once "
        "(strongest signal of a systemic, not one-off, problem):"
    )
    if compound.empty:
        print("  none - failures (if any) look isolated to single metrics.")
    for _, r in compound.head(top_n).iterrows():
        failed = [m for m in METRICS if r[m] < threshold]
        print(f"  - failed [{', '.join(failed)}]  \"{str(r['user_input'])[:90]}\"")

    if "synthesizer_name" in df.columns and df["synthesizer_name"].notna().any():
        print("\nFailure rate by question type (synthesizer):")
        by_type = df.groupby("synthesizer_name")
        rates = by_type.apply(lambda g: (g[METRICS] < threshold).to_numpy().mean())
        for name, rate in rates.sort_values(ascending=False).items():
            n = len(by_type.get_group(name))
            print(f"  - {name:30s} {rate:.0%} of metric checks failed (n={n})")
            if rate > 0.3:
                print(f"      -> question type '{name}' looks systemically weak, not just a few bad rows")

    print("\nWorst-performing questions per metric:")
    for metric in METRICS:
        low_count = (df[metric] < threshold).sum()
        if low_count == 0:
            continue
        worst = df.sort_values(metric).head(top_n)
        print(f"\n  {metric} ({DIAGNOSIS[metric]}):")
        for _, r in worst.iterrows():
            print(f"    {r[metric]:.2f}  \"{str(r['user_input'])[:80]}\"")

    print("\n" + "=" * 72)
    return df


if __name__ == "__main__":
    analyze()
