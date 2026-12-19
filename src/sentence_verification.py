
from hallucination import HallucinationDetector
from sentence_selection import SentenceSelector


class SentenceEvidenceVerifier:

    def __init__(
        self,
        threshold=0.80,
        relevance_threshold=0.40,
        top_sentences=3,
        embedding_model=None
    ):

        self.detector = HallucinationDetector()

        self.selector = SentenceSelector(
            threshold=relevance_threshold,
            model=embedding_model
        )

        self.threshold = threshold

        self.top_sentences = top_sentences

        print("Sentence evidence verifier initialized")


    def build_evidence_map(self, documents):

        return {
            f"E{i}": document
            for i, document in enumerate(documents, 1)
        }


    def verify_single_claim(self, item, evidence_map):

        claim = item["claim"]

        cited_ids = list(
            dict.fromkeys(
                item.get("evidence_ids", [])
            )
        )

        valid_ids = [
            eid for eid in cited_ids
            if eid in evidence_map
        ]

        invalid_ids = [
            eid for eid in cited_ids
            if eid not in evidence_map
        ]

        if valid_ids:

            selected_ids = valid_ids

            verification_scope = "cited"

        else:

            selected_ids = list(evidence_map.keys())

            verification_scope = "all_retrieved"

        comparisons = []

        filtered_evidence = []

        verified_chunks = set()

        total_sentence_candidates = 0

        # Examine each candidate evidence chunk

        for eid in selected_ids:

            document = evidence_map[eid]

            sentences = self.selector.split_sentences(
                document["content"]
            )

            total_sentence_candidates += len(sentences)

            selected_sentences = (
                self.selector.select_sentences(
                    claim=claim,
                    evidence=document["content"],
                    top_k=self.top_sentences
                )
            )

            if not selected_sentences:

                filtered_evidence.append({
                    "evidence_id": eid,
                    "chunk_id": document["chunk_id"],
                    "reason": "no_relevant_sentences"
                })

                continue

            verified_chunks.add(eid)

            # Verify each selected sentence

            for sentence_item in selected_sentences:

                sentence = sentence_item["sentence"]

                result = self.detector.verify_claim(
                    premise=sentence,
                    hypothesis=claim
                )

                comparisons.append({

                    "evidence_id": eid,

                    "chunk_id": document["chunk_id"],

                    "url": document["url"],

                    "sentence": sentence,

                    "relevance_score":
                        sentence_item["similarity"],

                    "label": result["label"],

                    "confidence": result["confidence"],

                    "scores": result["scores"]

                })

        supporting = [

            result for result in comparisons

            if result["label"] == "entailment"

            and result["confidence"] >= self.threshold

        ]

        contradicting = [

            result for result in comparisons

            if result["label"] == "contradiction"

            and result["confidence"] >= self.threshold

        ]

        # Aggregate sentence-level predictions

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

            "verification_method": "sentence_level",

            "status": status,

            "supporting_evidence": list(
                dict.fromkeys(
                    r["evidence_id"]
                    for r in supporting
                )
            ),

            "contradicting_evidence": list(
                dict.fromkeys(
                    r["evidence_id"]
                    for r in contradicting
                )
            ),

            "comparisons": comparisons,

            "filtered_evidence": filtered_evidence,

            "total_candidates": len(selected_ids),

            "total_verified": len(verified_chunks),

            "total_sentence_candidates":
                total_sentence_candidates,

            "total_sentence_comparisons":
                len(comparisons),

            "relevance_filter_enabled": True

        }


    def verify_claims(self, claims, documents):

        evidence_map = self.build_evidence_map(
            documents
        )

        return [

            self.verify_single_claim(
                item,
                evidence_map
            )

            for item in claims

        ]

def main():

    verifier = SentenceEvidenceVerifier()

    documents = [

        {
            "chunk_id": "ocd_test_001",

            "url": "synthetic_test",

            "content": (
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
                "signs, symptoms, and treatment options."
            )
        }

    ]

    claims = [

        {
            "claim":
                "Obsessions are uncontrollable thoughts.",

            "evidence_ids": ["E1"]
        },

        {
            "claim":
                "Compulsions are repetitive behaviors.",

            "evidence_ids": ["E1"]
        },

        {
            "claim":
                "OCD symptoms most commonly start "
                "between late childhood and young adulthood.",

            "evidence_ids": ["E1"]
        },

        {
            "claim":
                "OCD symptoms can never begin during childhood.",

            "evidence_ids": ["E1"]
        },

        {
            "claim":
                "OCD can be completely cured in seven days.",

            "evidence_ids": []
        },

        {
            "claim":
                "New Delhi is the capital of India.",

            "evidence_ids": []
        }

    ]

    results = verifier.verify_claims(
        claims,
        documents
    )

    print("\n--- SENTENCE LEVEL VERIFICATION ---")

    for i, result in enumerate(results, 1):

        print("\n" + "=" * 60)

        print(f"Claim {i}: {result['claim']}")

        print("Status:", result["status"])

        print(
            "Supporting evidence:",
            result["supporting_evidence"]
        )

        print(
            "Contradicting evidence:",
            result["contradicting_evidence"]
        )

        print(
            "Candidate sentences:",
            result["total_sentence_candidates"]
        )

        print(
            "NLI comparisons:",
            result["total_sentence_comparisons"]
        )

        for comparison in result["comparisons"]:

            print("\nSentence:", comparison["sentence"])

            print(
                "Similarity:",
                round(comparison["relevance_score"], 4)
            )

            print("Label:", comparison["label"])

            print(
                "Confidence:",
                round(comparison["confidence"], 4)
            )


if __name__ == "__main__":
    main()
