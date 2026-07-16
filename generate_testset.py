"""Steps 2-3: generate a synthetic test dataset from the docs corpus with
ragas' TestsetGenerator and export it to rag_test_suite.csv.
"""

from openai import OpenAI
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory
from ragas.testset import TestsetGenerator

import config
from load_documents import load_documents


def generate_testset(testset_size: int = config.TESTSET_SIZE):
    print(f"Loading documents from '{config.DOCS_DIR}'...")
    docs = load_documents(config.DOCS_DIR)
    if not docs:
        raise RuntimeError(f"No .txt/.md/.pdf documents found in '{config.DOCS_DIR}'.")
    print(f"Loaded {len(docs)} document(s)/page(s).")

    client = OpenAI(api_key=config.OPENAI_API_KEY)
    generator = TestsetGenerator(
        llm=llm_factory(config.GENERATOR_MODEL, client=client),
        embedding_model=OpenAIEmbeddings(client=client, model=config.EMBEDDING_MODEL),
    )

    print(f"Generating {testset_size} test questions (this can take a while)...")
    testset = generator.generate_with_langchain_docs(docs, testset_size=testset_size)

    testset.to_csv(config.TEST_SUITE_CSV)
    print(f"Saved {len(testset.to_pandas())} questions to '{config.TEST_SUITE_CSV}'.")
    return testset


if __name__ == "__main__":
    generate_testset()
