"""Entry point for the full ragas RAG evaluation pipeline.

Usage:
    export OPENAI_API_KEY=sk-...
    python main.py                     # run everything: generate -> evaluate -> analyze
    python main.py --step generate     # only generate + export rag_test_suite.csv
    python main.py --step evaluate     # only run batch evaluation from the csv
    python main.py --step analyze      # only analyze rag_evaluation_results.csv
    python main.py --testset-size 20   # quick smoke test with fewer questions
"""

import argparse
import asyncio


def main():
    parser = argparse.ArgumentParser(description="ragas RAG evaluation pipeline")
    parser.add_argument(
        "--step",
        choices=["generate", "evaluate", "analyze", "all"],
        default="all",
        help="which stage of the pipeline to run",
    )
    parser.add_argument(
        "--testset-size",
        type=int,
        default=None,
        help="override the number of generated questions (default: 100)",
    )
    args = parser.parse_args()

    import config

    testset_size = args.testset_size or config.TESTSET_SIZE

    if args.step in ("generate", "all"):
        from generate_testset import generate_testset

        generate_testset(testset_size)

    if args.step in ("evaluate", "all"):
        from evaluate import run_batch_evaluation

        asyncio.run(run_batch_evaluation())

    if args.step in ("analyze", "all"):
        from analyze_failures import analyze

        analyze()


if __name__ == "__main__":
    main()

