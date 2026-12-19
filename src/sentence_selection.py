from text_normalization import normalize_text
import re
import numpy as np

from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

SENTENCE_THRESHOLD = 0.40

TOP_SENTENCES = 3


class SentenceSelector:

    def __init__(
        self,
        threshold=SENTENCE_THRESHOLD,
        model=None
    ):

        self.threshold = threshold

        self.model = (
            model
            if model is not None
            else SentenceTransformer(MODEL_NAME)
        )

        print("Sentence selector initialized")


    def split_sentences(self, text):



        if not text or not text.strip():
            return []

        # Normalize Unicode and whitespace
        normalized_text = normalize_text(text)

        # Split only at sentence-ending punctuation
        sentences = re.split(
            r"(?<=[.!?])\s+",
            normalized_text
        )

        cleaned_sentences = []

        seen = set()

        for sentence in sentences:

            sentence = sentence.strip()

            # Ignore very short fragments
            if len(sentence.split()) < 4:
                continue

            key = sentence.casefold()

            # Remove duplicate sentences
            if key not in seen:

                cleaned_sentences.append(sentence)

                seen.add(key)

        return cleaned_sentences


    def select_sentences(
        self,
        claim,
        evidence,
        top_k=TOP_SENTENCES
    ):

        if not claim.strip():
            raise ValueError("Claim cannot be empty")

        if top_k < 1:
            raise ValueError("top_k must be positive")

        sentences = self.split_sentences(evidence)

        if not sentences:
            return []

        # Generate embeddings in a single batch

        embeddings = self.model.encode(
            [claim] + sentences,
            normalize_embeddings=True
        )

        claim_embedding = embeddings[0]

        sentence_embeddings = embeddings[1:]

        # Calculate cosine similarity

        similarities = np.dot(
            sentence_embeddings,
            claim_embedding
        )

        ranked_sentences = []

        for sentence, similarity in zip(
            sentences,
            similarities
        ):

            score = float(similarity)

            ranked_sentences.append({
                "sentence": sentence,
                "similarity": score,
                "relevant": score >= self.threshold
            })

        ranked_sentences.sort(
            key=lambda item: item["similarity"],
            reverse=True
        )

        selected_sentences = [
            item
            for item in ranked_sentences
            if item["relevant"]
        ]

        return selected_sentences[:top_k]


def main():

    selector = SentenceSelector()

    evidence = (
        "Obsessive-compulsive disorder (OCD) "
        "is a disorder marked by uncontrollable "
        "and recurring thoughts (obsessions), "
        "repetitive and excessive behaviors "
        "(compulsions), or both. "
        "OCD symptoms can begin any time but "
        "usually start between late childhood "
        "and young adulthood. "
        "Digital brochures and fact sheets with "
        "more information about OCD, including "
        "signs, symptoms, and treatment options. "
        "Available for free in print and online."
    )

    claims = [

        "Obsessions are uncontrollable thoughts.",

        "Compulsions are repetitive behaviors.",

        "OCD symptoms most commonly start between "
        "late childhood and young adulthood.",

        "OCD symptoms can never begin during childhood.",

        "OCD can be completely cured in seven days.",

        "New Delhi is the capital of India."

    ]

    print("\n--- SENTENCE SEGMENTATION ---")

    sentences = selector.split_sentences(evidence)

    for i, sentence in enumerate(sentences, 1):

        print(f"\nSentence {i}: {sentence}")

    for i, claim in enumerate(claims, 1):

        print("\n" + "=" * 60)

        print(f"Claim {i}: {claim}")

        selected = selector.select_sentences(
            claim,
            evidence
        )

        if not selected:

            print("No relevant sentences found")

            continue

        for rank, item in enumerate(selected, 1):

            print(f"\nRank: {rank}")

            print("Sentence:", item["sentence"])

            print(
                f"Similarity: "
                f"{item['similarity']:.4f}"
            )

        print(
            "\nTotal selected sentences:",
            len(selected)
        )


if __name__ == "__main__":
    main()
