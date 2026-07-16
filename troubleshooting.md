### Exceed Token limits

## Problem
log line Running experiment: 0%|...| 0/102 is ragas's own progress bar name — this is the scoring phase in evaluate.py, not the answer-generation phase. I checked the installed ragas/instructor source (ragas/experiment.py:170-184) and the root cause is:

1. ExperimentProtocol.arun() fires all 102 rows as concurrent asyncio tasks with no concurrency cap — it just does asyncio.as_completed(tasks) on the whole dataset at once (ragas/experiment.py:170-189). Each row makes 4 sequential LLM calls (context_recall → faithfulness → answer_relevancy → correctness), but the rows all start together, so you get a burst of concurrent gpt-4o-mini calls that instantly saturates your 200k TPM limit.
2. Instructor's default retry is 1 attempt, no backoff (instructor/v2/core/patch.py:54: max_retries: int | AsyncRetrying = 1). Since evaluate.py never passes max_retries to llm_factory(...), a single 429 just kills that row's metric permanently — hence "Max retries exceeded. Total attempts: 1" and the "Task failed" warnings for ~⅓ of rows.


## Resolution
1. Concurrency cap — asyncio.Semaphore(config.EVAL_CONCURRENCY) (new RAG_EVAL_CONCURRENCY env var, default 3) now bounds how many rows score at once. Previously ragas's arun() fired all 102 rows simultaneously, so the initial burst instantly exhausted your 200k TPM budget.
2. Retry with backoff — llm_factory(..., max_retries=retry_policy) passes a tenacity.AsyncRetrying (6 attempts, random exponential backoff 1–30s) through to instructor, replacing its default of 1 attempt/no backoff. So a transient 429 now backs off and retries instead of permanently failing that row's metric.

Just re-run python evaluate.py. If you're still hitting limits with 3 concurrent rows, lower it further with RAG_EVAL_CONCURRENCY=1; if it runs cleanly, you can likely bump it up for speed.