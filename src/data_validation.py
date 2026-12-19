
import json
from pathlib import Path
import hashlib

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"

REQUIRED_FIELDS = [
    "source",
    "topic",
    "title",
    "url",
    "collected_at",
    "word_count",
    "content"
]


def validate_documents():

    files = sorted(DATA_DIR.rglob("*.json"))

    valid = 0
    invalid = 0
    total_words = 0
    seen = set()

    for file in files:

        try:
            with open(file, encoding="utf-8") as f:
                doc = json.load(f)

            missing = [
                field for field in REQUIRED_FIELDS
                if field not in doc
            ]

            if missing:
                raise ValueError(f"Missing fields: {missing}")

            content = doc["content"]

            if not isinstance(content, str):
                raise ValueError("Invalid content type")

            words = len(content.split())

            if words < 100:
                raise ValueError("Insufficient content")

            if words != doc["word_count"]:
                raise ValueError("Word count mismatch")

            if not doc["url"].startswith("https://"):
                raise ValueError("Invalid source URL")

            fingerprint = hashlib.sha256(
                " ".join(content.split()).encode("utf-8")
            ).hexdigest()

            if fingerprint in seen:
                raise ValueError("Duplicate content")

            seen.add(fingerprint)

            valid += 1
            total_words += words

            print(f"[VALID] {file.name} - {words} words")

        except Exception as e:
            invalid += 1
            print(f"[INVALID] {file.name}: {e}")

    print("\n--- VALIDATION SUMMARY ---")
    print(f"Total documents: {len(files)}")
    print(f"Valid documents: {valid}")
    print(f"Invalid documents: {invalid}")
    print(f"Total valid words: {total_words}")


if __name__ == "__main__":
    validate_documents()

