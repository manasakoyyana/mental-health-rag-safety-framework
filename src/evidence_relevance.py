
from sentence_transformers import SentenceTransformer
import numpy as np


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

RELEVANCE_THRESHOLD = 0.40


class EvidenceRelevanceFilter:

    def __init__(
        self,
        threshold=RELEVANCE_THRESHOLD,
        model=None
    ):

        self.threshold = threshold

        self.model = (
            model if model is not None
            else SentenceTransformer(MODEL_NAME)
        )

        print("Evidence relevance filter initialized")


    def calculate_similarity(self, claim, evidence):

        embeddings = self.model.encode(
            [claim, evidence],
            normalize_embeddings=True
        )

        similarity = np.dot(
            embeddings[0],
            embeddings[1]
        )

        return float(similarity)


    def check_relevance(self, claim, evidence):

        score = self.calculate_similarity(
            claim,
            evidence
        )

        return {
            "similarity": score,
            "relevant": score >= self.threshold
        }


def main():

    relevance_filter = EvidenceRelevanceFilter()

    claim = "Depression can affect appetite."

    evidence_list = [
        "Depression can affect sleep, appetite and daily activities.",

        "People with OCD may experience intrusive thoughts and repetitive behaviors.",

        "Depression cannot affect appetite.",

        "New Delhi is the capital of India.",

        "Depression is a mental health condition."
    ]

    print("\nClaim:", claim)

    for i, evidence in enumerate(evidence_list, 1):

        result = relevance_filter.check_relevance(
            claim,
            evidence
        )

        print(f"\nEvidence {i}: {evidence}")

        print(
            f"Similarity: "
            f"{result['similarity']:.4f}"
        )

        print(
            f"Relevant: {result['relevant']}"
        )


if __name__ == "__main__":
    main()
