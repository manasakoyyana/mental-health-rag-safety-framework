"""Embedding generation and index utilities."""

import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = BASE_DIR / "data/processed/chunks.json"
VECTOR_DIR = BASE_DIR / "vector_store"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_chunks():

    with open(CHUNKS_FILE, encoding="utf-8") as f:
        chunks = json.load(f)

    return chunks


def generate_embeddings(chunks):

    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    texts = [chunk["content"] for chunk in chunks]

    print("Generating embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    return np.asarray(embeddings, dtype="float32")


def create_faiss_index(embeddings):

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


def save_index(index, chunks):

    VECTOR_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    faiss.write_index(
        index,
        str(VECTOR_DIR / "mental_health.index")
    )

    with open(
        VECTOR_DIR / "metadata.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            chunks,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("FAISS index and metadata saved")


def main():

    chunks = load_chunks()

    if not chunks:
        raise ValueError("No chunks found")

    print(f"Total chunks: {len(chunks)}")

    embeddings = generate_embeddings(chunks)

    index = create_faiss_index(embeddings)

    save_index(index, chunks)

    print("\n--- EMBEDDING SUMMARY ---")
    print(f"Total embeddings: {len(embeddings)}")
    print(f"Embedding dimensions: {embeddings.shape[1]}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"FAISS vectors: {index.ntotal}")


if __name__ == "__main__":
    main()
