import os

from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError(
        "OPENAI_API_KEY environment variable is not set. "
        "Export it before running, e.g.: export OPENAI_API_KEY=sk-..."
    )

# --- paths -------------------------------------------------------------
DOCS_DIR = os.environ.get("RAG_DOCS_DIR", "docs")
TEST_SUITE_CSV = os.environ.get("RAG_TEST_SUITE_CSV", "rag_test_suite.csv")
EVAL_RESULTS_CSV = os.environ.get("RAG_EVAL_RESULTS_CSV", "rag_evaluation_results.csv")

# --- testset generation --------------------------------------------------
TESTSET_SIZE = int(os.environ.get("RAG_TESTSET_SIZE", 100))
GENERATOR_MODEL = os.environ.get("RAG_GENERATOR_MODEL", "gpt-4o-mini")

# --- RAG system under test (used to answer the generated questions) ------
RAG_ANSWER_MODEL = os.environ.get("RAG_ANSWER_MODEL", "gpt-4o-mini")
RAG_CHUNK_SIZE = int(os.environ.get("RAG_CHUNK_SIZE", 1000))
RAG_CHUNK_OVERLAP = int(os.environ.get("RAG_CHUNK_OVERLAP", 150))
RAG_TOP_K = int(os.environ.get("RAG_TOP_K", 4))

# --- shared embedding + evaluator models ----------------------------------
EMBEDDING_MODEL = os.environ.get("RAG_EMBEDDING_MODEL", "text-embedding-3-small")
EVAL_MODEL = os.environ.get("RAG_EVAL_MODEL", "gpt-4o-mini")
# How many rows ragas scores concurrently. Keep this low for accounts on lower
# OpenAI rate-limit tiers (e.g. 200k TPM); raise it if your tier allows more.
EVAL_CONCURRENCY = int(os.environ.get("RAG_EVAL_CONCURRENCY", 3))

# --- systemic failure analysis --------------------------------------------
FAILURE_THRESHOLD = float(os.environ.get("RAG_FAILURE_THRESHOLD", 0.5))

# --- Langfuse (tracing + score reporting) ---------------------------------
LANGFUSE_PUBLIC_KEY = os.environ.get("LANGFUSE_PUBLIC_KEY")
LANGFUSE_SECRET_KEY = os.environ.get("LANGFUSE_SECRET_KEY")
LANGFUSE_HOST = os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com")
