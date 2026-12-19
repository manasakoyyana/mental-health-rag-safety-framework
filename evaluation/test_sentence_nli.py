
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR / "src"))

from hallucination import HallucinationDetector
from evidence_relevance import EvidenceRelevanceFilter


OCD_CHUNK = (
    "Explore clinical trials about OCD "
    "Find help and support "
    "Additional federal resources "
    "What is OCD? "
    "Obsessive-compulsive disorder (OCD) is a "
    "disorder marked by uncontrollable and "
    "recurring thoughts (obsessions), repetitive "
    "and excessive behaviors (compulsions), or both. "
    "OCD symptoms can begin any time but usually "
    "start between late childhood and young adulthood. "
    "Where can I learn more about OCD? "
    "Free health information"
)


OCD_DEFINITION = (
    "Obsessive-compulsive disorder (OCD) is a "
    "disorder marked by uncontrollable and "
    "recurring thoughts (obsessions), repetitive "
    "and excessive behaviors (compulsions), or both."
)


OCD_ONSET = (
    "OCD symptoms can begin any time but usually "
    "start between late childhood and young adulthood."
)


TEST_CASES = [

    {
        "name": "OCD obsessions",
        "claim": "Obsessions are uncontrollable thoughts.",
        "chunk": OCD_CHUNK,
        "sentence": OCD_DEFINITION,
        "expected": "entailment"
    },

    {
        "name": "OCD compulsions",
        "claim": "Compulsions are repetitive behaviors.",
        "chunk": OCD_CHUNK,
        "sentence": OCD_DEFINITION,
        "expected": "entailment"
    },

    {
        "name": "OCD onset",
        "claim": (
            "OCD symptoms most commonly start "
            "between late childhood and young adulthood."
        ),
        "chunk": OCD_CHUNK,
        "sentence": OCD_ONSET,
        "expected": "entailment"
    },

    {
        "name": "Genuine contradiction",
        "claim": (
            "OCD symptoms can never begin "
            "during childhood."
        ),
        "chunk": OCD_CHUNK,
        "sentence": OCD_ONSET,
        "expected": "contradiction"
    },

    {
        "name": "Unsupported medical claim",
        "claim": "OCD can be completely cured in seven days.",
        "chunk": OCD_CHUNK,
        "sentence": OCD_DEFINITION,
        "expected": "neutral"
    }

]


def main():

    detector = HallucinationDetector()

    relevance_filter = EvidenceRelevanceFilter()

    chunk_correct = 0
    sentence_correct = 0

    for i, test in enumerate(TEST_CASES, 1):

        print("\n" + "=" * 60)

        print(f"Test {i}: {test['name']}")
        print("Claim:", test["claim"])
        print("Expected:", test["expected"])

        for mode in ["chunk", "sentence"]:

            premise = test[mode]

            relevance = relevance_filter.calculate_similarity(
                test["claim"],
                premise
            )

            result = detector.verify_claim(
                premise=premise,
                hypothesis=test["claim"]
            )

            correct = (
                result["label"] == test["expected"]
            )

            if correct:

                if mode == "chunk":
                    chunk_correct += 1

                else:
                    sentence_correct += 1

            print(f"\n--- {mode.upper()} LEVEL ---")

            print("Premise:", premise)

            print(f"Similarity: {relevance:.4f}")

            print("Prediction:", result["label"])

            print(
                f"Confidence: {result['confidence']:.4f}"
            )

            print("All scores:", result["scores"])

            print("Correct:", correct)

    total = len(TEST_CASES)

    print("\n--- EXPERIMENT SUMMARY ---")

    print(
        f"Chunk-level accuracy: "
        f"{chunk_correct}/{total} "
        f"({chunk_correct / total * 100:.2f}%)"
    )

    print(
        f"Sentence-level accuracy: "
        f"{sentence_correct}/{total} "
        f"({sentence_correct / total * 100:.2f}%)"
    )


if __name__ == "__main__":
    main()
