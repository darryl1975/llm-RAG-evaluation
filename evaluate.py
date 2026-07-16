"""Steps 4-5: run the RAG pipeline over every question in rag_test_suite.csv,
score the results with ragas metrics, and save rag_evaluation_results.csv.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from openai import AsyncOpenAI, OpenAI
from pydantic import BaseModel
from ragas import Dataset, experiment
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerCorrectness, AnswerRelevancy, ContextRecall, Faithfulness
from tenacity import AsyncRetrying, stop_after_attempt, wait_random_exponential

import config
from load_documents import load_documents
from rag_pipeline import SimpleRAG


class EvalResult(BaseModel):
    user_input: str
    response: str
    retrieved_contexts: list[str]
    reference: str
    synthesizer_name: str
    context_recall: float
    faithfulness: float
    answer_relevancy: float
    correctness: float


def _answer_questions(df: pd.DataFrame, rag: SimpleRAG, max_workers: int = 8) -> list[dict]:
    """Run the RAG pipeline over every question, in parallel (I/O bound OpenAI calls)."""

    def _answer_row(item):
        idx, row = item
        answer, contexts = rag.answer(row["user_input"])
        return {
            "user_input": row["user_input"],
            "response": answer,
            "retrieved_contexts": contexts,
            "reference": str(row.get("reference", "")),
            "synthesizer_name": str(row.get("synthesizer_name", "")),
        }

    rows = [None] * len(df)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for i, result in enumerate(pool.map(_answer_row, enumerate(df.to_dict("records")))):
            rows[i] = result
            if (i + 1) % 10 == 0 or (i + 1) == len(df):
                print(f"  answered {i + 1}/{len(df)} questions")
    return rows


async def run_batch_evaluation() -> pd.DataFrame:
    df = pd.read_csv(config.TEST_SUITE_CSV)
    print(f"Loaded {len(df)} questions from '{config.TEST_SUITE_CSV}'.")

    print(f"Loading documents from '{config.DOCS_DIR}' to build the RAG system under test...")
    docs = load_documents(config.DOCS_DIR)
    sync_client = OpenAI(api_key=config.OPENAI_API_KEY)
    rag = SimpleRAG(
        docs,
        sync_client,
        embed_model=config.EMBEDDING_MODEL,
        chat_model=config.RAG_ANSWER_MODEL,
        chunk_size=config.RAG_CHUNK_SIZE,
        chunk_overlap=config.RAG_CHUNK_OVERLAP,
        top_k=config.RAG_TOP_K,
    )

    print(f"Generating answers for {len(df)} questions with the RAG pipeline...")
    rows = _answer_questions(df, rag)
    dataset = Dataset(name="rag_evaluation", backend="inmemory", data=rows)

    async_client = AsyncOpenAI(api_key=config.OPENAI_API_KEY)
    # Instructor only makes a single attempt per call by default, so a lone 429
    # permanently fails that row's metric. Retry with backoff instead.
    retry_policy = AsyncRetrying(
        stop=stop_after_attempt(6),
        wait=wait_random_exponential(min=1, max=30),
        reraise=True,
    )
    evaluator_llm = llm_factory(config.EVAL_MODEL, client=async_client, max_retries=retry_policy)
    evaluator_embeddings = OpenAIEmbeddings(client=async_client, model=config.EMBEDDING_MODEL)

    context_recall_metric = ContextRecall(llm=evaluator_llm)
    faithfulness_metric = Faithfulness(llm=evaluator_llm)
    answer_relevancy_metric = AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings)
    correctness_metric = AnswerCorrectness(llm=evaluator_llm, embeddings=evaluator_embeddings)

    # ragas' experiment.arun() launches every row as a concurrent task with no
    # cap, so all 102 rows start hammering the API at once and blow through the
    # per-minute token limit immediately. Bound how many rows score at a time.
    eval_semaphore = asyncio.Semaphore(config.EVAL_CONCURRENCY)

    @experiment(EvalResult)
    async def run_evaluation(row):
        async with eval_semaphore:
            context_recall_result = await context_recall_metric.ascore(
                user_input=row["user_input"],
                retrieved_contexts=row["retrieved_contexts"],
                reference=row["reference"],
            )
            faithfulness_result = await faithfulness_metric.ascore(
                user_input=row["user_input"],
                response=row["response"],
                retrieved_contexts=row["retrieved_contexts"],
            )
            answer_relevancy_result = await answer_relevancy_metric.ascore(
                user_input=row["user_input"],
                response=row["response"],
            )
            correctness_result = await correctness_metric.ascore(
                user_input=row["user_input"],
                response=row["response"],
                reference=row["reference"],
            )
        return EvalResult(
            user_input=row["user_input"],
            response=row["response"],
            retrieved_contexts=row["retrieved_contexts"],
            reference=row["reference"],
            synthesizer_name=row["synthesizer_name"],
            context_recall=context_recall_result.value,
            faithfulness=faithfulness_result.value,
            answer_relevancy=answer_relevancy_result.value,
            correctness=correctness_result.value,
        )

    print(f"Scoring {len(rows)} answers with ragas (context_recall, faithfulness, "
          f"answer_relevancy, correctness)...")
    result = await run_evaluation.arun(dataset)
    result_df = result.to_pandas()
    result_df.to_csv(config.EVAL_RESULTS_CSV, index=False)
    print(f"Saved evaluation results to '{config.EVAL_RESULTS_CSV}'.")
    return result_df


if __name__ == "__main__":
    asyncio.run(run_batch_evaluation())
