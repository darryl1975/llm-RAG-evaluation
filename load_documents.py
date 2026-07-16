"""Step 1: load raw documents (.txt, .md, .pdf) from a docs folder."""

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document

TEXT_SUFFIXES = {".txt", ".md", ".markdown"}
PDF_SUFFIXES = {".pdf"}


def load_documents(docs_dir: str) -> list[Document]:
    """Load every supported file under docs_dir into a list of langchain Documents."""
    docs_path = Path(docs_dir)
    if not docs_path.is_dir():
        raise FileNotFoundError(f"Docs folder not found: {docs_path.resolve()}")

    documents: list[Document] = []
    for path in sorted(docs_path.rglob("*")):
        if not path.is_file():
            continue

        suffix = path.suffix.lower()
        try:
            if suffix in PDF_SUFFIXES:
                loaded = PyPDFLoader(str(path)).load()
            elif suffix in TEXT_SUFFIXES:
                loaded = TextLoader(str(path), encoding="utf-8").load()
            else:
                continue
        except Exception as exc:
            print(f"  skipping {path.name}: {exc}")
            continue

        for doc in loaded:
            doc.metadata["source"] = path.name
        documents.extend(loaded)

    return documents


if __name__ == "__main__":
    import config

    docs = load_documents(config.DOCS_DIR)
    print(f"Loaded {len(docs)} document(s)/page(s) from '{config.DOCS_DIR}':")
    for doc in docs:
        print(f"  - {doc.metadata.get('source')} ({len(doc.page_content)} chars)")
