
import sys
import time
import json

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR))

from pipeline import MentalHealthRAG
from claim_extraction import ClaimExtractor
from evidence_verification import EvidenceVerifier
from sentence_verification import SentenceEvidenceVerifier

from evaluation.metrics import (
    calculate_verification_metrics,
    print_metrics
)


class ComparativeRAG:

    def __init__(self):

        print("\nInitializing comparative pipeline...")

        self.rag = MentalHealthRAG()

        self.extractor = ClaimExtractor()

        embedding_model = self.rag.retriever.model

        self.chunk_verifier = EvidenceVerifier(
            threshold=0.80,
            relevance_threshold=0.40,
            use_relevance_filter=True,
            embedding_model=embedding_model
        )

        self.sentence_verifier = SentenceEvidenceVerifier(
            threshold=0.80,
            relevance_threshold=0.40,
            top_sentences=3,
            embedding_model=embedding_model
        )

        # Reuse the same NLI model for verification
        self.sentence_verifier.detector = (
            self.chunk_verifier.detector
        )

        print("Comparative pipeline initialized")


    def compare(self, query, top_k=5):

        start = time.perf_counter()

        print("\nGenerating RAG response...")

        rag_result = self.rag.generate_response(
            query=query,
            top_k=top_k
        )

        response = rag_result["response"]

        documents = rag_result["retrieved_documents"]

        rag_time = time.perf_counter() - start

        print("Extracting factual claims...")

        start = time.perf_counter()

        claims = self.extractor.extract_claims(response)

        extraction_time = time.perf_counter() - start

        if not claims:

            raise ValueError(
                "No factual claims extracted"
            )

        print("Running chunk-level verification...")

        start = time.perf_counter()

        chunk_results = (
            self.chunk_verifier.verify_claims(
                claims,
                documents
            )
        )

        chunk_time = time.perf_counter() - start

        print("Running sentence-level verification...")

        start = time.perf_counter()

        sentence_results = (
            self.sentence_verifier.verify_claims(
                claims,
                documents
            )
        )

        sentence_time = time.perf_counter() - start

        chunk_metrics = (
            calculate_verification_metrics(
                chunk_results
            )
        )

        sentence_metrics = (
            calculate_verification_metrics(
                sentence_results
            )
        )

        sentence_metrics["total_sentence_candidates"] = sum(
            r["total_sentence_candidates"]
            for r in sentence_results
        )

        sentence_metrics["total_sentence_comparisons"] = sum(
            r["total_sentence_comparisons"]
            for r in sentence_results
        )

        changes = []

        for i, (old, new) in enumerate(
            zip(chunk_results, sentence_results),
            1
        ):

            if old["status"] != new["status"]:

                changes.append({

                    "claim_number": i,

                    "claim": old["claim"],

                    "chunk_status": old["status"],

                    "sentence_status": new["status"]

                })

        return {

            "query": query,

            "response": response,

            "retrieved_documents": documents,

            "extracted_claims": claims,

            "chunk_results": chunk_results,

            "sentence_results": sentence_results,

            "chunk_metrics": chunk_metrics,

            "sentence_metrics": sentence_metrics,

            "classification_changes": changes,

            "timing": {

                "rag_seconds": round(rag_time, 3),

                "extraction_seconds":
                    round(extraction_time, 3),

                "chunk_verification_seconds":
                    round(chunk_time, 3),

                "sentence_verification_seconds":
                    round(sentence_time, 3)

            }

        }

def save_result(result):

    output_dir = BASE_DIR / "evaluation" / "results"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_dir / "comparative_tests.jsonl"
    )

    with open(
        output_file,
        "a",
        encoding="utf-8"
    ) as file:

        file.write(
            json.dumps(
                result,
                ensure_ascii=False
            ) + "\n"
        )

    print("\nResult saved to:", output_file)


def main():

    pipeline = ComparativeRAG()

    while True:

        query = input(
            "\nEnter question (or exit): "
        ).strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        try:

            result = pipeline.compare(query)

            print("\n--- GENERATED RAG RESPONSE ---")

            print(result["response"])

            print("\n--- CHUNK-LEVEL METRICS ---")

            print_metrics(result["chunk_metrics"])

            print("\n--- SENTENCE-LEVEL METRICS ---")

            print_metrics(result["sentence_metrics"])

            print("\n--- CLASSIFICATION CHANGES ---")

            for change in result[
                "classification_changes"
            ]:

                print(
                    f"\nClaim {change['claim_number']}: "
                    f"{change['claim']}"
                )

                print(
                    f"{change['chunk_status']} "
                    f"-> {change['sentence_status']}"
                )

            print("\nTotal changed classifications:")

            print(
                len(result["classification_changes"])
            )

            print("\n--- EXECUTION TIME ---")

            for key, value in result["timing"].items():

                print(f"{key}: {value} seconds")

            save_result(result)

        except Exception as e:

            print(f"Comparison failed: {e}")


if __name__ == "__main__":
    main()
