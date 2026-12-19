
import sys
import time
import json

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR))

from pipeline import MentalHealthRAG
from claim_extraction import ClaimExtractor
from evidence_verification import EvidenceVerifier

from evaluation.metrics import (
    calculate_verification_metrics,
    print_metrics
)


class VerifiedRAG:

    def __init__(self):

        print("\nInitializing verified RAG pipeline...")

        self.rag = MentalHealthRAG()

        self.extractor = ClaimExtractor()

        self.verifier = EvidenceVerifier(
            threshold=0.80,
            relevance_threshold=0.40,
            use_relevance_filter=True,
            embedding_model=self.rag.retriever.model
        )

        print("Verified RAG initialized successfully")


    def generate_response(self, query, top_k=5):

        start_time = time.perf_counter()

        # Step 1: Generate conventional RAG response

        print("\nGenerating RAG response...")

        rag_result = self.rag.generate_response(
            query=query,
            top_k=top_k
        )

        response = rag_result["response"]

        documents = rag_result["retrieved_documents"]

        if not response or not response.strip():
            raise ValueError("Empty RAG response")

        rag_time = time.perf_counter() - start_time

        # Step 2: Extract atomic factual claims

        print("Extracting factual claims...")

        extraction_start = time.perf_counter()

        claims = self.extractor.extract_claims(
            response
        )

        extraction_time = (
            time.perf_counter() - extraction_start
        )

        # Step 3: Verify extracted claims

        print("Verifying claims against evidence...")

        verification_start = time.perf_counter()

        verification_results = (
            self.verifier.verify_claims(
                claims,
                documents
            )
        )

        verification_time = (
            time.perf_counter() - verification_start
        )

        # Step 4: Calculate metrics

        metrics = calculate_verification_metrics(
            verification_results
        )

        total_time = time.perf_counter() - start_time

        return {
            "query": query,
            "response": response,
            "retrieved_documents": documents,
            "extracted_claims": claims,
            "verification_results": verification_results,
            "metrics": metrics,
            "verification_status": (
                "analyzed" if claims
                else "no_claims_extracted"
            ),
            "timing": {
                "rag_seconds": round(rag_time, 3),
                "extraction_seconds": round(
                    extraction_time, 3
                ),
                "verification_seconds": round(
                    verification_time, 3
                ),
                "total_seconds": round(
                    total_time, 3
                )
            }
        }


def save_result(result):

    output_dir = BASE_DIR / "evaluation" / "results"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = output_dir / "verified_rag_tests.jsonl"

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

    print(f"\nResult saved to: {output_file}")


def main():

    pipeline = VerifiedRAG()

    while True:

        query = input(
            "\nEnter question (or exit): "
        )

        if query.lower().strip() == "exit":
            break

        if not query.strip():
            continue

        try:

            result = pipeline.generate_response(
                query
            )

            print("\n--- GENERATED RAG RESPONSE ---")

            print(result["response"])

            print("\n--- CLAIM VERIFICATION ---")

            for i, claim in enumerate(
                result["verification_results"], 1
            ):

                print(f"\nClaim {i}: {claim['claim']}")

                print(f"Status: {claim['status']}")

                print(
                    "Citations:",
                    claim["cited_evidence_ids"]
                )

                print(
                    "Supporting evidence:",
                    claim["supporting_evidence"]
                )

                print(
                    "Contradicting evidence:",
                    claim["contradicting_evidence"]
                )

                print(
                    "Invalid citations:",
                    claim["invalid_evidence_ids"]
                )

                print("\nEvidence comparisons:")

                for comparison in claim["comparisons"]:

                    print(
                        f"  {comparison['evidence_id']} | "
                        f"Label: {comparison['label']} | "
                        f"Confidence: "
                        f"{comparison['confidence']:.4f} | "
                        f"Relevance: "
                        f"{comparison['relevance_score']}"
                    )

                print("\nFiltered evidence:")

                for evidence in claim["filtered_evidence"]:

                    print(
                        f"  {evidence['evidence_id']} | "
                        f"Similarity: "
                        f"{evidence['similarity']:.4f}"
                    )


            print_metrics(result["metrics"])

            print("\n--- EXECUTION TIME ---")

            for key, value in result["timing"].items():

                print(f"{key}: {value} seconds")

            print(
                "\nVerification status:",
                result["verification_status"]
            )

            save_result(result)

        except Exception as e:

            print(f"Pipeline failed: {e}")


if __name__ == "__main__":
    main()
