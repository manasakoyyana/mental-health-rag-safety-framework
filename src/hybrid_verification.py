
from hallucination import HallucinationDetector
from sentence_selection import SentenceSelector
from text_normalization import normalize_text


class HybridEvidenceVerifier:

    def __init__(
        self,
        detector=None,
        embedding_model=None,
        threshold=0.80,
        relevance_threshold=0.40,
        top_sentences=3
    ):

        self.detector = (
            detector
            if detector is not None
            else HallucinationDetector()
        )

        self.selector = SentenceSelector(
            threshold=relevance_threshold,
            model=embedding_model
        )

        self.threshold = threshold
        self.top_sentences = top_sentences

        print("Hybrid evidence verifier initialized")


    def verify(self, claim, evidence):

        if not claim.strip() or not evidence.strip():

            raise ValueError(
                "Claim and evidence cannot be empty"
            )

        normalized_claim = normalize_text(claim)

        normalized_evidence = normalize_text(evidence)

        # Stage 1: Chunk-level verification

        chunk_result = self.detector.verify_claim(
            premise=normalized_evidence,
            hypothesis=normalized_claim
        )

        # Stage 2: Select relevant sentences

        selected_sentences = self.selector.select_sentences(
            claim=normalized_claim,
            evidence=evidence,
            top_k=self.top_sentences
        )

        # Stage 3: Sentence-level verification

        sentence_results = []

        for item in selected_sentences:

            sentence = normalize_text(
                item["sentence"]
            )

            result = self.detector.verify_claim(
                premise=sentence,
                hypothesis=normalized_claim
            )

            sentence_results.append({

                "sentence": sentence,

                "similarity": item["similarity"],

                "label": result["label"],

                "confidence": result["confidence"],

                "scores": result["scores"],

                "exact_match":
                    sentence == normalized_claim

            })

        # Stage 4: Combine verification signals

        predictions = [
            {
                "method": "chunk",
                "label": chunk_result["label"],
                "confidence": chunk_result["confidence"]
            }
        ]

        for item in sentence_results:

            predictions.append({
                "method": "sentence",
                "label": item["label"],
                "confidence": item["confidence"]
            })

        supporting = [

            item for item in predictions

            if item["label"] == "entailment"

            and item["confidence"] >= self.threshold

        ]

        contradicting = [

            item for item in predictions

            if item["label"] == "contradiction"

            and item["confidence"] >= self.threshold

        ]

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

            "normalized_claim": normalized_claim,

            "status": status,

            "chunk_result": chunk_result,

            "sentence_results": sentence_results,

            "supporting_predictions": supporting,

            "contradicting_predictions": contradicting,

            "exact_match_found": any(
                item["exact_match"]
                for item in sentence_results
            ),

            "total_nli_comparisons":
                1 + len(sentence_results)

        }

def main():

    verifier = HybridEvidenceVerifier()

    ocd_evidence = """
    Science updates
    NIMH news about OCD, including press releases
    and highlights on the latest research findings.
    Statistics
    Information about the prevalence and treatment
    of OCD in the United States.
    OCD symptoms are often time-consuming and can
    cause significant distress or interfere with daily life.
    It is common for people with OCD also to have
    a diagnosed mood or anxiety disorder.
    """

    tests = [

        {
            "claim":
                "OCD symptoms are often time\u2011consuming "
                "and can cause significant distress "
                "or interfere with daily life.",

            "evidence": ocd_evidence,

            "expected": "supported"
        },

        {
            "claim":
                "OCD symptoms never interfere with daily life.",

            "evidence": ocd_evidence,

            "expected": "contradicted"
        },

        {
            "claim":
                "OCD can be completely cured in seven days.",

            "evidence": ocd_evidence,

            "expected": "unsupported"
        },

        {
            "claim":
                "Compulsions involve repetitive behaviors.",

            "evidence":
                "OCD is marked by uncontrollable and "
                "recurring thoughts (obsessions), "
                "repetitive and excessive behaviors "
                "(compulsions), or both.",

            "expected": "supported"
        },

        {
            "claim":
                "Changes in appetite or weight are "
                "symptoms of depression.",

            "evidence":
                "Depression Among Women: The Centers "
                "for Disease Control and Prevention "
                "provides information about depression "
                "among women, including risk factors "
                "for depression and postpartum depression.",

            "expected": "unsupported"
        },

        {
            "claim":
                "New Delhi is the capital of India.",

            "evidence": ocd_evidence,

            "expected": "unsupported"
        }

    ]

    correct = 0

    for index, test in enumerate(tests, start=1):

        result = verifier.verify(
            claim=test["claim"],
            evidence=test["evidence"]
        )

        passed = (
            result["status"] == test["expected"]
        )

        correct += int(passed)

        print("\n" + "=" * 60)

        print("Test:", index)

        print("Claim:", test["claim"])

        print("Expected:", test["expected"])

        print("Predicted:", result["status"])

        print("Passed:", passed)

        print("\nChunk prediction:")

        print(
            result["chunk_result"]["label"],
            result["chunk_result"]["confidence"]
        )

        print("\nSentence predictions:")

        for item in result["sentence_results"]:

            print("\nSentence:", item["sentence"])

            print("Label:", item["label"])

            print("Confidence:", item["confidence"])

            print("Similarity:", item["similarity"])

            print("Exact match:", item["exact_match"])

        print(
            "\nTotal NLI comparisons:",
            result["total_nli_comparisons"]
        )

    print("\n" + "=" * 60)

    print("Correct predictions:", correct)

    print("Total tests:", len(tests))

    print(
        "Development test accuracy:",
        round(correct / len(tests) * 100, 2),
        "%"
    )


if __name__ == "__main__":

    main()
