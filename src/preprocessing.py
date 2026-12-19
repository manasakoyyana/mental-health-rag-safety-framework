"""Text preprocessing utilities."""

import json
import re
from pathlib import Path
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def clean_text(text):

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def load_documents():

    documents = []

    for file in sorted(RAW_DIR.rglob("*.json")):

        with open(file, encoding="utf-8") as f:
            document = json.load(f)

        documents.append(document)

    return documents


def create_chunks(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    all_chunks = []

    for doc in documents:

        text = clean_text(doc["content"])

        chunks = splitter.split_text(text)

        for index, chunk in enumerate(chunks):

            chunk_data = {
                "chunk_id": (
                    f"{doc['source']}_"
                    f"{doc['topic']}_{index}"
                ),
                "source": doc["source"],
                "topic": doc["topic"],
                "title": doc["title"],
                "url": doc["url"],
                "collected_at": doc["collected_at"],
                "chunk_index": index,
                "content": chunk,
                "word_count": len(chunk.split())
            }

            all_chunks.append(chunk_data)

        print(
            f"{doc['topic']}: "
            f"{len(chunks)} chunks created"
        )

    return all_chunks


def save_chunks(chunks):

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = PROCESSED_DIR / "chunks.json"

    with open(
        output_file, "w", encoding="utf-8"
    ) as f:

        json.dump(
            chunks,
            f,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nSaved to: {output_file}")


def main():

    documents = load_documents()

    print(f"Total documents: {len(documents)}")

    if not documents:
        raise ValueError("No documents found")

    chunks = create_chunks(documents)

    save_chunks(chunks)

    print("\n--- PREPROCESSING SUMMARY ---")
    print(f"Total documents: {len(documents)}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Chunk size: {CHUNK_SIZE}")
    print(f"Chunk overlap: {CHUNK_OVERLAP}")


if __name__ == "__main__":
    main()
