##To view them on Langfuse Cloud:

1. Traces table — Go to your project → Tracing → Traces. Each row is one rag-query trace. Click the gear/column-settings icon above the table and enable the Scores column (or the individual metric columns) — you'll see all 4 values inline per trace.
2. Trace detail view — Click into any trace; the right-hand panel has a Scores section listing context_recall, faithfulness, answer_relevancy, correctness with their numeric values for that specific run.
3. Scores tab — In the left nav, Tracing → Scores lists every score across all traces in a flat table — filter by name to isolate one metric, or by trace/time range.
4. Dashboards / aggregate view — Analytics → Dashboards (or the built-in "Scores" widget) lets you chart each metric's average/distribution over time — useful for tracking regression across evaluation runs since each run re-pushes scores to new traces.
5. Filtering — In the Traces table, use Filters → Scores to add a condition like faithfulness < 0.7 to surface low-scoring rows for debugging.

If you don't see the scores at all, double check config.LANGFUSE_HOST points to https://cloud.langfuse.com (or your region's cloud host) and that langfuse.flush() completed without error before the process exited (evaluate.py:168 already does this).
