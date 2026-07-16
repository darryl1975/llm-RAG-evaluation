"""A minimal RAG system (chunk -> embed -> retrieve -> answer) used as the
'system under test' whose answers/retrieved contexts get scored by ragas.

Kept dependency-light (no vector DB) since only ragas, langchain-community
and openai are pinned dependencies -- retrieval is plain cosine similarity
over OpenAI embeddings held in memory with numpy.
"""

from __future__ import annotations

import numpy as np
from langchain_core.documents import Document
from openai import OpenAI

RAG_PROMPT_TEMPLATE = """Answer the question using ONLY the context below. \
If the context does not contain the answer, say you don't know.

Context:
{context}

Question: {question}

Answer:"""


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks = []
    step = max(chunk_size - overlap, 1)
    for start in range(0, len(text), step):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break
    return chunks


class SimpleRAG:
    def __init__(
        self,
        documents: list[Document],
        client: OpenAI,
        embed_model: str,
        chat_model: str,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        top_k: int = 4,
        embed_batch_size: int = 100,
    ):
        self.client = client
        self.embed_model = embed_model
        self.chat_model = chat_model
        self.top_k = top_k

        self.chunks: list[dict] = []
        for doc in documents:
            for text in chunk_text(doc.page_content, chunk_size, chunk_overlap):
                self.chunks.append({"text": text, "source": doc.metadata.get("source", "unknown")})
        if not self.chunks:
            raise ValueError("No text chunks were produced from the supplied documents.")

        texts = [c["text"] for c in self.chunks]
        vectors = self._embed(texts, batch_size=embed_batch_size)
        self._matrix = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-8)

    def _embed(self, texts: list[str], batch_size: int = 100) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = self.client.embeddings.create(model=self.embed_model, input=batch)
            vectors.extend(item.embedding for item in resp.data)
        return np.array(vectors, dtype=np.float32)

    def retrieve(self, query: str, k: int | None = None) -> list[str]:
        k = k or self.top_k
        q_vec = self._embed([query])[0]
        q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-8)
        sims = self._matrix @ q_vec
        top_idx = np.argsort(sims)[::-1][:k]
        return [self.chunks[i]["text"] for i in top_idx]

    def answer(self, question: str) -> tuple[str, list[str]]:
        contexts = self.retrieve(question)
        prompt = RAG_PROMPT_TEMPLATE.format(context="\n\n---\n\n".join(contexts), question=question)
        resp = self.client.chat.completions.create(
            model=self.chat_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return resp.choices[0].message.content.strip(), contexts
