"""Document retrieval utilities."""

import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
VECTOR_DIR = BASE_DIR / "vector_store"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class MentalHealthRetriever:

    def __init__(self):

        print("Loading embedding model...")

        self.model = SentenceTransformer(
            MODEL_NAME
        )

        print("Loading FAISS index...")

        self.index = faiss.read_index(
            str(VECTOR_DIR / "mental_health.index")
        )

        with open(
            VECTOR_DIR / "metadata.json",
            encoding="utf-8"
        ) as f:

            self.metadata = json.load(f)

        if self.index.ntotal != len(self.metadata):
            raise ValueError(
                "Index and metadata count mismatch"
            )

        print("Retriever initialized successfully")


    def retrieve(self, query, top_k=5):

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k < 1:
            raise ValueError("top_k must be positive")

        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype="float32"
        )

        scores, indices = self.index.search(
            query_embedding,
            min(top_k, self.index.ntotal)
        )

        results = []

        for score, index in zip(
            scores[0], indices[0]
        ):

            if index == -1:
                continue

            chunk = self.metadata[int(index)]

            results.append({
                "chunk_id": chunk["chunk_id"],
                "topic": chunk["topic"],
                "title": chunk["title"],
                "source": chunk["source"],
                "url": chunk["url"],
                "content": chunk["content"],
                "similarity_score": float(score)
            })

        return results


def main():

    retriever = MentalHealthRetriever()

    while True:

        query = input(
            "\nEnter your question (or exit): "
        )

        if query.lower().strip() == "exit":
            break

        if not query.strip():
            continue

        results = retriever.retrieve(
            query,
            top_k=5
        )

        for i, result in enumerate(results, 1):

            print(f"\n--- RESULT {i} ---")
            print(f"Topic: {result['topic']}")
            print(f"Source: {result['source']}")
            print(f"Score: {result['similarity_score']:.4f}")
            print(f"URL: {result['url']}")
            print(f"Content: {result['content']}")


if __name__ == "__main__":
    main()
