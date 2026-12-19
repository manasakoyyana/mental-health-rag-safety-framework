"""Hallucination detection utilities."""

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


MODEL_NAME = "cross-encoder/nli-deberta-v3-small"


class HallucinationDetector:

    def __init__(self):

        print("Loading NLI tokenizer...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME
        )

        print("Loading NLI model...")

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(MODEL_NAME)
        )

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        self.model.to(self.device)
        self.model.eval()

        self.labels = self.model.config.id2label

        print(f"Device: {self.device}")
        print(f"Labels: {self.labels}")
        print("NLI model initialized successfully")


    def verify_claim(self, premise, hypothesis):

        if not premise.strip() or not hypothesis.strip():
            raise ValueError(
                "Premise and hypothesis cannot be empty"
            )

        inputs = self.tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():

            outputs = self.model(**inputs)

            probabilities = torch.softmax(
                outputs.logits,
                dim=-1
            )[0]

        predicted_index = int(
            torch.argmax(probabilities).item()
        )

        predicted_label = self.labels[
            predicted_index
        ].lower()

        scores = {
            self.labels[i].lower(): float(score)
            for i, score in enumerate(
                probabilities.tolist()
            )
        }

        return {
            "premise": premise,
            "hypothesis": hypothesis,
            "label": predicted_label,
            "confidence": float(
                probabilities[predicted_index].item()
            ),
            "scores": scores
        }


def main():

    detector = HallucinationDetector()

    while True:

        premise = input(
            "\nEnter evidence (or exit): "
        )

        if premise.lower().strip() == "exit":
            break

        hypothesis = input(
            "Enter generated claim: "
        )

        result = detector.verify_claim(
            premise,
            hypothesis
        )

        print("\n--- NLI VERIFICATION ---")

        print(f"Prediction: {result['label']}")

        print(
            f"Confidence: "
            f"{result['confidence']:.4f}"
        )

        print("\nAll scores:")

        for label, score in result["scores"].items():

            print(f"{label}: {score:.4f}")


if __name__ == "__main__":
    main()
