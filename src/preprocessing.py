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



BOILERPLATE_PATTERNS = [

    r"^on this page$",

    r"^additional federal resources$",

    r"^find help and support$",

    r"^free health information$",

    r"^explore clinical trials(?: about .*)?$",

    r"^where can i learn more about .*\?$",

    r"^why is nimh studying .*\?$",

    r"^how is nimh research addressing .*\?$",

    r"^last reviewed:.*$",

    r"^last updated:.*$",

    r"^subscribe to.*$",

    r"^follow us.*$",

    r"^share this page$",

    r"^skip to main content$",

    r"^back to top$",

    r"^privacy policy$",

    r"^accessibility$"

]


def is_boilerplate(line):

    normalized = line.strip()

    return any(
        re.fullmatch(
            pattern,
            normalized,
            flags=re.IGNORECASE
        )
        for pattern in BOILERPLATE_PATTERNS
    )


def clean_text(text):

    lines = text.splitlines()

    cleaned_lines = []

    for line in lines:

        line = re.sub(
            r"[ \t]+",
            " ",
            line
        ).strip()

        if not line:
            continue

        if is_boilerplate(line):
            continue

        cleaned_lines.append(line)

    cleaned_text = "\n".join(cleaned_lines)

    return cleaned_text.strip()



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

    original_words = sum(
        len(doc["content"].split())
        for doc in documents
    )

    cleaned_words = sum(
        len(clean_text(doc["content"]).split())
        for doc in documents
    )

    removed_words = original_words - cleaned_words

    print("\n--- CLEANING STATISTICS ---")

    print("Original words:", original_words)

    print("Cleaned words:", cleaned_words)

    print("Removed words:", removed_words)

    if original_words:

        print(
            f"Removal rate: "
            f"{removed_words / original_words * 100:.2f}%"
        )


if __name__ == "__main__":
    main()
