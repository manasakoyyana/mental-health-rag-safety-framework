
import sys
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR / "src"))

from hallucination import HallucinationDetector
from text_normalization import normalize_text


FULL_CHUNK = """
Science updates
NIMH news about OCD, including press releases
and highlights on the latest research findings.
Statistics
Information about the prevalence and treatment
of OCD in the United States.
OCD symptoms are often time-consuming and can
cause significant distress or interfere with daily life.
It is common for people with OCD also to have
a diagnosed mood or anxiety disorder
"""


RELEVANT_SENTENCE = (
    "OCD symptoms are often time-consuming "
    "and can cause significant distress "
    "or interfere with daily life."
)


CLAIM = (
    "OCD symptoms are often time\u2011consuming "
    "and can cause significant distress "
    "or interfere with daily life."
)


def run_experiment():

    detector = HallucinationDetector()

    experiments = [

        {
            "name": "A - Original full chunk",
            "premise": FULL_CHUNK,
            "hypothesis": CLAIM
        },

        {
            "name": "B - Normalized full chunk",
            "premise": normalize_text(FULL_CHUNK),
            "hypothesis": normalize_text(CLAIM)
        },

        {
            "name": "C - Relevant sentence",
            "premise": RELEVANT_SENTENCE,
            "hypothesis": CLAIM
        },

        {
            "name": "D - Normalized sentence",
            "premise": normalize_text(RELEVANT_SENTENCE),
            "hypothesis": normalize_text(CLAIM)
        }

    ]

    for experiment in experiments:

        result = detector.verify_claim(
            premise=experiment["premise"],
            hypothesis=experiment["hypothesis"]
        )

        print("\n" + "=" * 60)

        print("Experiment:", experiment["name"])

        print("Expected label: entailment")

        print("Predicted label:", result["label"])

        print(
            "Confidence:",
            round(result["confidence"], 4)
        )

        print("Scores:", result["scores"])

        print(
            "Exact text match:",
            experiment["premise"]
            == experiment["hypothesis"]
        )


if __name__ == "__main__":

    run_experiment()
