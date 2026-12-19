
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_FILE = (
    BASE_DIR
    / "evaluation"
    / "results"
    / "verified_rag_tests.jsonl"
)


def load_latest_result(question):

    if not RESULTS_FILE.exists():
        raise FileNotFoundError(
            "Verification results not found"
        )

    latest = None

    with open(
        RESULTS_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            if not line.strip():
                continue

            result = json.loads(line)

            if (
                result["query"].strip().lower()
                == question.strip().lower()
            ):
                latest = result

    if latest is None:
        raise ValueError("Question not found")

    return latest


def diagnose_claim(result, claim_number):

    claims = result["verification_results"]

    if not 1 <= claim_number <= len(claims):
        raise ValueError("Invalid claim number")

    claim = claims[claim_number - 1]

    evidence_map = {
        f"E{i}": document
        for i, document in enumerate(
            result["retrieved_documents"], 1
        )
    }

    print("\n--- CLAIM DIAGNOSTICS ---")

    print("Claim:", claim["claim"])
    print("Status:", claim["status"])
    print("Citations:", claim["cited_evidence_ids"])

    print("\n--- VERIFIED EVIDENCE ---")

    for comparison in claim["comparisons"]:

        eid = comparison["evidence_id"]
        document = evidence_map[eid]

        print(f"\nEvidence: {eid}")
        print("Topic:", document["topic"])
        print("Content:", document["content"])
        print("Label:", comparison["label"])
        print("Confidence:", comparison["confidence"])
        print("Relevance:", comparison["relevance_score"])

    print("\n--- FILTERED EVIDENCE ---")

    for filtered in claim["filtered_evidence"]:

        eid = filtered["evidence_id"]
        document = evidence_map[eid]

        print(f"\nEvidence: {eid}")
        print("Topic:", document["topic"])
        print("Content:", document["content"])
        print("Similarity:", filtered["similarity"])


def main():

    tests = [
        (
            "What are the common signs of OCD?",
            [1, 7, 20]
        ),
        (
            "What is the difference between "
            "bipolar disorder and depression?",
            [20, 45]
        )
    ]

    for question, claim_numbers in tests:

        print("\n" + "=" * 60)
        print("Question:", question)

        result = load_latest_result(question)

        for number in claim_numbers:

            print(f"\nClaim number: {number}")

            diagnose_claim(result, number)


if __name__ == "__main__":
    main()
