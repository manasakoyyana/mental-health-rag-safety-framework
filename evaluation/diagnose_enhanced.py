
import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

RESULT_FILE = (
    BASE_DIR
    / "evaluation"
    / "results"
    / "enhanced_rag_tests.jsonl"
)


def load_results():

    with open(
        RESULT_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def diagnose(query):

    results = load_results()

    matching = [
        result for result in results
        if result["query"].strip().lower()
        == query.strip().lower()
    ]

    if not matching:

        print("No matching result found")
        return

    result = matching[-1]

    print("\n--- ORIGINAL ADAPTIVE CLAIMS ---")

    for item in result.get(
        "adaptive_verification", []
    ):

        if item["final_status"] == "supported":

            print("\nClaim:", item["claim"])

            print(
                "Initial status:",
                item["initial_status"]
            )

            print(
                "Final status:",
                item["final_status"]
            )

    correction = result.get("correction", {})

    context = correction.get(
        "correction_context", {}
    )

    evidence_map = context.get("evidence", {})

    recheck = result.get(
        "correction_verification", {}
    )

    print("\n--- FAILED CORRECTED CLAIMS ---")

    for item in recheck.get(
        "verification_results", []
    ):

        if item["passed"]:
            continue

        print("\n" + "=" * 60)

        print("Claim:", item["claim"])

        print("Status:", item["status"])

        print(
            "Citations:",
            item["cited_evidence_ids"]
        )

        for evidence_id in item[
            "cited_evidence_ids"
        ]:

            document = evidence_map.get(
                evidence_id
            )

            if document:

                print("\nEvidence ID:", evidence_id)

                print(
                    "Chunk ID:",
                    document["chunk_id"]
                )

                print(
                    "Evidence content:",
                    document["content"]
                )

        print("\n--- NLI COMPARISONS ---")

        for comparison in item.get(
            "comparisons", []
        ):

            print(
                "Evidence:",
                comparison["evidence_id"]
            )

            print(
                "Relevance:",
                comparison["relevance_score"]
            )

            print("Label:", comparison["label"])

            print(
                "Confidence:",
                comparison["confidence"]
            )

            print(
                "Scores:",
                comparison["scores"]
            )

        print("\n--- FILTERED EVIDENCE ---")

        for filtered in item.get(
            "filtered_evidence", []
        ):

            print(filtered)


if __name__ == "__main__":

    query = input("Enter test question: ")

    diagnose(query)
