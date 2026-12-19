
from retrieval import MentalHealthRetriever


class ClaimEvidenceRetriever:

    def __init__(
        self,
        retriever=None,
        threshold=0.40,
        top_k=3
    ):

        self.retriever = (
            retriever
            if retriever is not None
            else MentalHealthRetriever()
        )

        self.threshold = threshold

        self.top_k = top_k

        print("Claim evidence retriever initialized")


    def retrieve_for_claim(
        self,
        claim,
        existing_documents=None
    ):

        if not claim.strip():

            raise ValueError(
                "Claim cannot be empty"
            )

        existing_documents = (
            existing_documents or []
        )

        existing_ids = {
            document["chunk_id"]
            for document in existing_documents
        }

        # Retrieve additional candidates

        candidates = self.retriever.retrieve(
            query=claim,
            top_k=self.top_k + len(existing_ids)
        )

        selected = []

        seen_ids = set(existing_ids)

        for document in candidates:

            chunk_id = document["chunk_id"]

            score = document["similarity_score"]

            # Avoid retrieving duplicate evidence

            if chunk_id in seen_ids:

                continue

            # Remove low-relevance evidence

            if score < self.threshold:

                continue

            new_document = document.copy()

            new_document["retrieval_method"] = (
                "claim_level"
            )

            new_document["retrieval_claim"] = claim

            selected.append(new_document)

            seen_ids.add(chunk_id)

            if len(selected) >= self.top_k:

                break

        return selected


    def retrieve_for_claims(
        self,
        claims,
        existing_documents=None
    ):

        results = []

        for item in claims:

            claim = item["claim"]

            documents = self.retrieve_for_claim(
                claim=claim,
                existing_documents=existing_documents
            )

            results.append({

                "claim": claim,

                "retrieved_documents": documents,

                "total_retrieved": len(documents)

            })

        return results

def main():

    retriever = ClaimEvidenceRetriever()

    claims = [

        "Depression can affect sleep.",

        "OCD compulsions involve repetitive behaviors.",

        "Bipolar disorder requires both manic and depressive episodes.",

        "Depression is a risk factor for suicidal thoughts and behaviors.",

        "OCD can be completely cured in seven days.",

        "New Delhi is the capital of India."

    ]

    for i, claim in enumerate(claims, 1):

        print("\n" + "=" * 60)

        print(f"Claim {i}: {claim}")

        documents = retriever.retrieve_for_claim(
            claim
        )

        print(
            "\nTotal retrieved:",
            len(documents)
        )

        if not documents:

            print("No relevant evidence found")

            continue

        for rank, document in enumerate(
            documents,
            1
        ):

            print(f"\n--- EVIDENCE {rank} ---")

            print("Topic:", document["topic"])

            print("Chunk ID:", document["chunk_id"])

            print(
                "Similarity:",
                round(
                    document["similarity_score"],
                    4
                )
            )

            print("URL:", document["url"])

            print("Content:", document["content"])


if __name__ == "__main__":

    main()
