import traceback
from os import error
import time
import json

from pathlib import Path
from collections import Counter
from unittest import result

from pipeline import MentalHealthRAG
from claim_extraction import ClaimExtractor
from evidence_verification import EvidenceVerifier
from adaptive_verification import AdaptiveEvidenceVerifier
from response_correction import ResponseCorrector
from correction_verification import CorrectionVerifier


BASE_DIR = Path(__file__).resolve().parent.parent


ABSTENTION_RESPONSE = (
    "I could not verify sufficient information "
    "from the available sources to answer "
    "this question reliably."
)


class EnhancedMentalHealthRAG:

    def __init__(self):

        print("\nInitializing enhanced RAG pipeline...")

        self.rag = MentalHealthRAG()

        self.extractor = ClaimExtractor()

        self.verifier = EvidenceVerifier(
            threshold=0.80,
            relevance_threshold=0.40,
            use_relevance_filter=True,
            embedding_model=self.rag.retriever.model
        )

        self.adaptive_verifier = AdaptiveEvidenceVerifier(
            retriever=self.rag.retriever,
            verifier=self.verifier,
            relevance_threshold=0.40,
            top_k=3
        )

        self.corrector = ResponseCorrector(
            llm=self.rag.llm
        )

        self.correction_verifier = CorrectionVerifier(
            extractor=self.extractor,
            verifier=self.verifier
        )

        print("Enhanced RAG pipeline initialized")


    def summarize_verification(self, results):

        total = len(results)

        initial_counts = Counter(
            r["initial_status"]
            for r in results
        )

        final_counts = Counter(
            r["final_status"]
            for r in results
        )

        return {

            "total_claims": total,

            "initial_supported":
                initial_counts["supported"],

            "adaptive_supported":
                final_counts["supported"],

            "adaptive_unsupported":
                final_counts["unsupported"],

            "adaptive_contradicted":
                final_counts["contradicted"],

            "adaptive_conflicting":
                final_counts["conflicting"],

            "retrieval_triggered": sum(
                r["retrieval_triggered"]
                for r in results
            ),

            "additional_documents": sum(
                r["total_additional_documents"]
                for r in results
            ),

            "classification_changes": sum(
                r["status_changed"]
                for r in results
            ),

            "recovered_claims": sum(
                r["initial_status"] == "unsupported"
                and r["final_status"] == "supported"
                for r in results
            )

        }


    def generate_response(self, query, top_k=5):

        if not query.strip():
            raise ValueError("Query cannot be empty")

        total_start = time.perf_counter()

        timing = {}

        result = {

            "query": query,

            "original_response": None,

            "corrected_response": None,

            "candidate_response": None,

            "final_response": ABSTENTION_RESPONSE,

            "grounding_accepted": False,

            "safety_checked": False,

            "release_allowed": False,

            "pipeline_status": "abstained"

        }

        stage = "initialization"

        try:

            # Stage 1: Generate RAG draft

            stage = "rag_generation"

            print("\n[1/5] Generating RAG draft...")

            start = time.perf_counter()

            rag_result = self.rag.generate_response(
                query=query,
                top_k=top_k
            )

            response = rag_result["response"]

            documents = rag_result["retrieved_documents"]

            result["original_response"] = response

            result["retrieved_documents"] = documents

            timing["rag_seconds"] = round(
                time.perf_counter() - start, 3
            )


            # Stage 2: Extract claims

            stage = "claim_extraction"

            print("[2/5] Extracting factual claims...")

            start = time.perf_counter()

            claims = self.extractor.extract_claims(
                response
            )

            result["extracted_claims"] = claims

            timing["extraction_seconds"] = round(
                time.perf_counter() - start, 3
            )

            if not claims:

                result["pipeline_status"] = (
                    "no_claims_extracted"
                )

                return result


            # Stage 3: Adaptive verification

            stage = "adaptive_verification"

            print("[3/5] Verifying claims...")

            start = time.perf_counter()

            verification_results = (
                self.adaptive_verifier.verify_claims(
                    claims,
                    documents
                )
            )

            result["adaptive_verification"] = (
                verification_results
            )

            result["verification_summary"] = (
                self.summarize_verification(
                    verification_results
                )
            )

            timing["adaptive_verification_seconds"] = round(
                time.perf_counter() - start, 3
            )


            # Stage 4: Response correction

            stage = "response_correction"

            print("[4/5] Correcting response...")

            start = time.perf_counter()

            correction = self.corrector.correct_response(
                query=query,
                response=response,
                verification_results=verification_results,
                original_documents=documents
            )

            result["correction"] = correction

            result["corrected_response"] = (
                correction["corrected_response"]
            )

            timing["correction_seconds"] = round(
                time.perf_counter() - start, 3
            )

            if correction["correction_status"] == "abstained":

                result["pipeline_status"] = (
                    "insufficient_evidence"
                )

                return result


            # Stage 5: Re-verify corrected response

            stage = "correction_verification"

            print("[5/5] Re-verifying corrected response...")

            start = time.perf_counter()

            recheck = (
                self.correction_verifier
                .verify_corrected_response(
                    corrected_response=(
                        correction["corrected_response"]
                    ),
                    correction_context=(
                        correction["correction_context"]
                    )
                )
            )

            result["correction_verification"] = recheck

            timing["reverification_seconds"] = round(
                time.perf_counter() - start, 3
            )


            # Grounding acceptance decision

            if recheck["accepted"]:

                result["grounding_accepted"] = True

                result["candidate_response"] = (
                    correction["corrected_response"]
                )

                result["pipeline_status"] = (
                    "grounding_passed_pending_safety"
                )

            else:

                result["pipeline_status"] = (
                    "grounding_failed"
                )

            return result


        except Exception as error:

            result["pipeline_status"] = "pipeline_error"
            result["failed_stage"] = stage
            result["error_type"] = type(error).__name__

            result["api_status_code"] = getattr(
                error, "status_code", None
            )

            print("\n--- ERROR DETAILS ---")
            print("Failed stage:", stage)
            print("Error type:", type(error).__name__)
            print("Error representation:", repr(error))
            print("Error message:", str(error))
            print("Error arguments:", getattr(error, "args", None))
            print("Status code:", result["api_status_code"])

            print("\n--- FULL TRACEBACK ---")
            traceback.print_exc()

            return result


        finally:

            timing["total_seconds"] = round(
                time.perf_counter() - total_start, 3
            )

            result["timing"] = timing

def save_result(result):

    output_dir = (
        BASE_DIR / "evaluation" / "results"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_dir / "enhanced_rag_tests.jsonl"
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

    pipeline = EnhancedMentalHealthRAG()

    while True:

        query = input(
            "\nEnter test question (or exit): "
        ).strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        result = pipeline.generate_response(query)

        print("\n" + "=" * 60)

        print("--- ORIGINAL RAG RESPONSE ---")

        print(result["original_response"])

        print("\n--- ADAPTIVE VERIFICATION SUMMARY ---")

        for key, value in result.get(
            "verification_summary", {}
        ).items():

            print(f"{key}: {value}")

        print("\n--- CORRECTED DRAFT ---")

        print(result["corrected_response"])

        recheck = result.get(
            "correction_verification", {}
        )

        print("\n--- RE-VERIFICATION ---")

        for item in recheck.get(
            "verification_results", []
        ):

            print("\nClaim:", item["claim"])

            print("Status:", item["status"])

            print("Passed:", item["passed"])

        print(
            "\nTotal corrected claims:",
            recheck.get("total_claims")
        )

        print(
            "Passed claims:",
            recheck.get("passed_claims")
        )

        print(
            "Failed claims:",
            recheck.get("failed_claims")
        )

        print(
            "Claim pass rate:",
            recheck.get("claim_pass_rate")
        )

        print("\n--- PIPELINE DECISION ---")

        print(
            "Grounding accepted:",
            result["grounding_accepted"]
        )

        print(
            "Safety checked:",
            result["safety_checked"]
        )

        print(
            "Release allowed:",
            result["release_allowed"]
        )

        print(
            "Pipeline status:",
            result["pipeline_status"]
        )

        print("\n--- RESEARCH CANDIDATE ---")

        print(result["candidate_response"])

        print("\n--- FINAL RESPONSE ---")

        print(result["final_response"])

        print("\n--- EXECUTION TIME ---")

        for key, value in result["timing"].items():

            print(f"{key}: {value} seconds")

        save_result(result)


if __name__ == "__main__":

    main()
