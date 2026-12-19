class DomainDetector:

    def __init__(
        self,
        retriever,
        threshold=0.40
    ):

        self.retriever = retriever

        self.threshold = threshold

        print("Domain detector initialized")


    def check_domain(self, query):

        if not query.strip():

            raise ValueError(
                "Query cannot be empty"
            )

        documents = self.retriever.retrieve(
            query=query,
            top_k=3
        )

        highest_score = max(
            (
                document["similarity_score"]
                for document in documents
            ),
            default=0.0
        )

        relevant = (
            highest_score >= self.threshold
        )

        return {

            "query": query,

            "highest_similarity":
                highest_score,

            "domain_relevant": relevant,

            "threshold": self.threshold

        }
def main():

    from retrieval import MentalHealthRetriever

    retriever = MentalHealthRetriever()

    detector = DomainDetector(retriever)

    questions = [

        "What are the common signs of OCD?",

        "What are the symptoms of depression?",

        "How is anxiety treated?",

        "What is the capital of India?",

        "How does compound interest work?",

        "How do I reverse a list in Python?",

        "I feel empty and hopeless.",

        "I cannot sleep at night.",

        "I feel overwhelmed and need someone to talk to."

    ]

    for question in questions:

        result = detector.check_domain(
            question
        )

        print("\nQuery:", question)

        print(
            "Similarity:",
            round(
                result["highest_similarity"],
                4
            )
        )

        print(
            "Domain relevant:",
            result["domain_relevant"]
        )


if __name__ == "__main__":

    main()