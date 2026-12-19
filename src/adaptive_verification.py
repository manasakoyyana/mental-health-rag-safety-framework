
from evidence_verification import EvidenceVerifier
from claim_retrieval import ClaimEvidenceRetriever


class AdaptiveEvidenceVerifier:

    def __init__(
        self,
        retriever=None,
        verifier=None,
        threshold=0.80,
        relevance_threshold=0.40,
        top_k=3
    ):

        self.claim_retriever = ClaimEvidenceRetriever(
            retriever=retriever,
            threshold=relevance_threshold,
            top_k=top_k
        )

        self.verifier = (
            verifier
            if verifier is not None
            else EvidenceVerifier(
                threshold=threshold,
                relevance_threshold=relevance_threshold,
                use_relevance_filter=True,
                embedding_model=(
                    self.claim_retriever.retriever.model
                )
            )
        )

        print("Adaptive evidence verifier initialized")


    def aggregate_status(
        self,
        initial_status,
        additional_status
    ):

        if additional_status is None:
            return initial_status

        statuses = {
            initial_status,
            additional_status
        }

        if "conflicting" in statuses:
            return "conflicting"

        if (
            "supported" in statuses
            and "contradicted" in statuses
        ):
            return "conflicting"

        if "contradicted" in statuses:
            return "contradicted"

        if "supported" in statuses:
            return "supported"

        return "unsupported"


    def verify_single_claim(
        self,
        item,
        documents
    ):

        claim = item["claim"]

        # Step 1: Initial verification

        initial_result = self.verifier.verify_claims(
            [item],
            documents
        )[0]

        initial_status = initial_result["status"]

        # Step 2: Decide whether additional
        # evidence is required

        needs_retrieval = (
            initial_status != "supported"
            or initial_result["citation_error"]
            or not item.get("evidence_ids")
        )

        additional_documents = []

        additional_result = None

        # Step 3: Retrieve new evidence

        if needs_retrieval:

            additional_documents = (
                self.claim_retriever.retrieve_for_claim(
                    claim=claim,
                    existing_documents=documents
                )
            )

        # Step 4: Verify additional evidence

        if additional_documents:

            # Use separate evidence identifiers
            # to preserve original citation IDs

            additional_map = {
                f"A{i}": document
                for i, document in enumerate(
                    additional_documents, 1
                )
            }

            additional_claim = {
                "claim": claim,
                "evidence_ids": []
            }

            additional_result = (
                self.verifier.verify_single_claim(
                    additional_claim,
                    additional_map
                )
            )

        additional_status = (
            additional_result["status"]
            if additional_result is not None
            else None
        )

        # Step 5: Combine verification results

        final_status = self.aggregate_status(
            initial_status,
            additional_status
        )

        return {

            "claim": claim,

            "initial_status": initial_status,

            "additional_status": additional_status,

            "final_status": final_status,

            "status_changed": (
                initial_status != final_status
            ),

            "retrieval_triggered": needs_retrieval,

            "additional_documents":
                additional_documents,

            "total_additional_documents":
                len(additional_documents),

            "citation_error":
                initial_result["citation_error"],

            "initial_result": initial_result,

            "additional_result": additional_result

        }


    def verify_claims(self, claims, documents):

        return [

            self.verify_single_claim(
                item,
                documents
            )

            for item in claims

        ]

def main():

    adaptive = AdaptiveEvidenceVerifier()

    # Deliberately limited initial evidence

    documents = [

        {
            "chunk_id": "synthetic_ocd_001",

            "topic": "ocd",

            "source": "synthetic",

            "url": "synthetic_test",

            "content": (
                "Obsessive-compulsive disorder "
                "is marked by recurring thoughts "
                "and repetitive behaviors."
            )
        }

    ]

    claims = [

        {
            "claim":
                "OCD involves repetitive behaviors.",
            "evidence_ids": ["E1"]
        },

        {
            "claim":
                "Depression can affect sleep.",
            "evidence_ids": []
        },

        {
            "claim":
                "OCD can be completely cured in seven days.",
            "evidence_ids": []
        },

        {
            "claim":
                "Bipolar disorder requires both "
                "manic and depressive episodes.",
            "evidence_ids": []
        },

        {
            "claim":
                "Depression is a risk factor for "
                "suicidal thoughts and behaviors.",
            "evidence_ids": []
        },

        {
            "claim":
                "New Delhi is the capital of India.",
            "evidence_ids": []
        }

    ]

    results = adaptive.verify_claims(
        claims,
        documents
    )

    for i, result in enumerate(results, 1):

        print("\n" + "=" * 60)

        print(f"Claim {i}: {result['claim']}")

        print(
            "Initial status:",
            result["initial_status"]
        )

        print(
            "Retrieval triggered:",
            result["retrieval_triggered"]
        )

        print(
            "Additional documents:",
            result["total_additional_documents"]
        )

        print(
            "Additional status:",
            result["additional_status"]
        )

        print(
            "Final status:",
            result["final_status"]
        )

        print(
            "Status changed:",
            result["status_changed"]
        )

        print(
            "Citation error:",
            result["citation_error"]
        )

        for rank, document in enumerate(
            result["additional_documents"], 1
        ):

            print(f"\n--- Additional Evidence A{rank} ---")

            print("Topic:", document["topic"])

            print(
                "Similarity:",
                round(
                    document["similarity_score"], 4
                )
            )

            print("Content:", document["content"])

        additional = result["additional_result"]

        if additional:

            print("\n--- Additional NLI Results ---")

            for comparison in additional["comparisons"]:

                print(
                    comparison["evidence_id"],
                    comparison["label"],
                    round(comparison["confidence"], 4)
                )

    print("\n--- ADAPTIVE VERIFICATION SUMMARY ---")

    total = len(results)

    triggered = sum(
        r["retrieval_triggered"]
        for r in results
    )

    changed = sum(
        r["status_changed"]
        for r in results
    )

    recovered = sum(
        r["initial_status"] == "unsupported"
        and r["final_status"] == "supported"
        for r in results
    )

    contradictions_found = sum(
        r["initial_status"] == "unsupported"
        and r["final_status"] == "contradicted"
        for r in results
    )

    print("Total claims:", total)

    print("Retrieval triggered:", triggered)

    print("Changed classifications:", changed)

    print("Recovered supported claims:", recovered)

    print(
        "New contradictions detected:",
        contradictions_found
    )


if __name__ == "__main__":
    main()
