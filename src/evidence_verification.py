import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR))

from evaluation.metrics import (
    calculate_verification_metrics,
    print_metrics
)
from hallucination import HallucinationDetector
from evidence_relevance import EvidenceRelevanceFilter

CONFIDENCE_THRESHOLD = 0.80


class EvidenceVerifier:

    
    def __init__(
        self,
        threshold=CONFIDENCE_THRESHOLD,
        relevance_threshold=0.40,
        use_relevance_filter=True,
        embedding_model=None
    ):

        self.detector = HallucinationDetector()
        self.threshold = threshold

        self.use_relevance_filter = use_relevance_filter

        self.relevance_filter = (
            EvidenceRelevanceFilter(
                threshold=relevance_threshold,
                model=embedding_model
            )
            if use_relevance_filter
            else None
        )

        print("Evidence verifier initialized")



    def build_evidence_map(self, documents):

        return {
            f"E{i}": doc
            for i, doc in enumerate(documents, 1)
        }


    
    def verify_single_claim(self, item, evidence_map):

        claim = item["claim"]

        cited_ids = list(
            dict.fromkeys(item.get("evidence_ids", []))
        )

        valid_ids = [
            eid for eid in cited_ids
            if eid in evidence_map
        ]

        invalid_ids = [
            eid for eid in cited_ids
            if eid not in evidence_map
        ]

        # Select candidate evidence

        if valid_ids:

            selected_ids = valid_ids
            verification_scope = "cited"

        else:

            selected_ids = list(evidence_map.keys())
            verification_scope = "all_retrieved"

        comparisons = []
        filtered_evidence = []

        # Single relevance-aware verification loop

        for eid in selected_ids:

            document = evidence_map[eid]
            relevance_score = None

            if self.use_relevance_filter:

                relevance = (
                    self.relevance_filter.check_relevance(
                        claim,
                        document["content"]
                    )
                )

                relevance_score = relevance["similarity"]

                if not relevance["relevant"]:

                    filtered_evidence.append({
                        "evidence_id": eid,
                        "chunk_id": document["chunk_id"],
                        "similarity": relevance_score
                    })

                    continue

            # NLI runs only on eligible evidence

            result = self.detector.verify_claim(
                premise=document["content"],
                hypothesis=claim
            )

            comparisons.append({
                "evidence_id": eid,
                "chunk_id": document["chunk_id"],
                "url": document["url"],
                "relevance_score": relevance_score,
                "label": result["label"],
                "confidence": result["confidence"],
                "scores": result["scores"]
            })

        # Validate comparison counts

        if (
            len(comparisons) + len(filtered_evidence)
            != len(selected_ids)
        ):
            raise RuntimeError(
                "Evidence verification count mismatch"
            )

        # Identify supporting evidence

        supporting = [
            result for result in comparisons
            if result["label"] == "entailment"
            and result["confidence"] >= self.threshold
        ]

        # Identify contradictory evidence

        contradicting = [
            result for result in comparisons
            if result["label"] == "contradiction"
            and result["confidence"] >= self.threshold
        ]

        # Determine final claim status

        if supporting and contradicting:

            status = "conflicting"

        elif contradicting:

            status = "contradicted"

        elif supporting:

            status = "supported"

        else:

            status = "unsupported"

        return {
            "claim": claim,
            "cited_evidence_ids": cited_ids,
            "invalid_evidence_ids": invalid_ids,
            "citation_error": bool(invalid_ids),
            "verification_scope": verification_scope,
            "status": status,

            "supporting_evidence": [
                r["evidence_id"] for r in supporting
            ],

            "contradicting_evidence": [
                r["evidence_id"] for r in contradicting
            ],

            "comparisons": comparisons,
            "filtered_evidence": filtered_evidence,
            "total_candidates": len(selected_ids),
            "total_verified": len(comparisons),

            "relevance_filter_enabled":
                self.use_relevance_filter
        }



    def verify_claims(self, claims, documents):

        evidence_map = self.build_evidence_map(
            documents
        )

        results = []

        for item in claims:

            result = self.verify_single_claim(
                item,
                evidence_map
            )

            results.append(result)

        return results


def main():

    verifier = EvidenceVerifier()

    # Synthetic evidence for development testing

    documents = [
        {
            "chunk_id": "test_001",
            "url": "synthetic_test",
            "content": (
                "Depression can affect sleep, "
                "appetite and daily activities."
            )
        },
        {
            "chunk_id": "test_002",
            "url": "synthetic_test",
            "content": (
                "People with OCD may experience "
                "intrusive thoughts and repetitive "
                "behaviors."
            )
        }
    ]

    claims = [
        {
            "claim": "Depression can affect sleep.",
            "evidence_ids": ["E1"]
        },
        {
            "claim": "Depression cannot affect sleep.",
            "evidence_ids": ["E1"]
        },
        {
            "claim": (
                "Depression can be completely "
                "cured in seven days."
            ),
            "evidence_ids": []
        },
        {
            "claim": (
                "People with OCD may experience "
                "intrusive thoughts."
            ),
            "evidence_ids": ["E2"]
        },
        {
            "claim": "Depression can affect appetite.",
            "evidence_ids": ["E9"]
        }
    ]

    results = verifier.verify_claims(
        claims,
        documents
    )

    print("\n--- EVIDENCE VERIFICATION ---")

    for i, result in enumerate(results, 1):

        print(f"\nClaim {i}: {result['claim']}")
        print(f"Status: {result['status']}")
        print(f"Scope: {result['verification_scope']}")

        print(
            "Supporting evidence:",
            result["supporting_evidence"]
        )

        print(
            "Contradicting evidence:",
            result["contradicting_evidence"]
        )

        print(
            "Invalid citations:",
            result["invalid_evidence_ids"]
        )

        for comparison in result["comparisons"]:

            print(
                f"  {comparison['evidence_id']}: "
                f"{comparison['label']} "
                f"({comparison['confidence']:.4f})"
            )
        
        print(
            "Total candidate evidence:",
            result["total_candidates"]
        )

        print(
            "Total verified evidence:",
            result["total_verified"]
        )

        print("\nFiltered evidence:")

        for evidence in result["filtered_evidence"]:

            print(
                f"  {evidence['evidence_id']}: "
                f"Similarity "
                f"{evidence['similarity']:.4f}"
            )

    metrics = calculate_verification_metrics(results)

    print_metrics(metrics)
        


if __name__ == "__main__":
    main()


