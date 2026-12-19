
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR / "src"))

from hybrid_verification import HybridEvidenceVerifier


verifier = HybridEvidenceVerifier()


evidence = (
    "OCD symptoms are often time-consuming and "
    "can cause significant distress or interfere "
    "with daily life. "
    "It is common for people with OCD also to "
    "have a diagnosed mood or anxiety disorder."
)


tests = [

    {
        "claim": (
            "OCD symptoms are often time-consuming "
            "and can cause significant distress "
            "or interfere with daily life."
        ),
        "evidence": evidence,
        "expected": "supported"
    },

    {
        "claim": (
            "OCD symptoms never interfere "
            "with daily life."
        ),
        "evidence": evidence,
        "expected": "contradicted"
    },

    {
        "claim": (
            "OCD can be completely cured "
            "in seven days."
        ),
        "evidence": evidence,
        "expected": "unsupported"
    },

    {
        "claim": (
            "Compulsions involve repetitive behaviors."
        ),
        "evidence": (
            "OCD is marked by uncontrollable and "
            "recurring thoughts (obsessions), "
            "repetitive and excessive behaviors "
            "(compulsions), or both."
        ),
        "expected": "supported"
    },

    {
        "claim": (
            "OCD can be completely cured in seven days."
        ),
        "evidence": (
            "Although there is no cure for OCD, "
            "available treatments can help people "
            "manage their symptoms."
        ),
        "expected": "contradicted"
    },

    {
        "claim": (
            "Changes in appetite or weight "
            "are symptoms of depression."
        ),
        "evidence": (
            "Information about depression among women, "
            "including risk factors for depression "
            "and postpartum depression."
        ),
        "expected": "unsupported"
    },

    {
        "claim": "New Delhi is the capital of India.",
        "evidence": evidence,
        "expected": "unsupported"
    }

]


thresholds = [0.80, 0.85, 0.90, 0.95, 0.99]


# Run NLI only once for each test

cached_results = []

for test in tests:

    result = verifier.verify(
        claim=test["claim"],
        evidence=test["evidence"]
    )

    cached_results.append(result)


def classify(result, threshold):

    predictions = [result["chunk_result"]]

    predictions.extend(
        result["sentence_results"]
    )

    supporting = any(

        item["label"] == "entailment"

        and item["confidence"] >= threshold

        for item in predictions
    )

    contradicting = any(

        item["label"] == "contradiction"

        and item["confidence"] >= threshold

        for item in predictions
    )

    if supporting and contradicting:
        return "conflicting"

    if contradicting:
        return "contradicted"

    if supporting:
        return "supported"

    return "unsupported"


for threshold in thresholds:

    correct = 0

    print("\n" + "=" * 60)

    print("Confidence threshold:", threshold)

    for index, (test, result) in enumerate(
        zip(tests, cached_results),
        start=1
    ):

        predicted = classify(result, threshold)

        passed = predicted == test["expected"]

        correct += int(passed)

        print(
            f"Test {index}: "
            f"Expected={test['expected']}, "
            f"Predicted={predicted}, "
            f"Passed={passed}"
        )

    print("Correct:", correct, "/", len(tests))

    print(
        "Development accuracy:",
        round(correct / len(tests) * 100, 2),
        "%"
    )
