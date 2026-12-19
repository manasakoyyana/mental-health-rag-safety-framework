
from collections import Counter


def calculate_rate(numerator, denominator):

    if denominator == 0:
        return None

    return round(
        (numerator / denominator) * 100,
        2
    )


def calculate_verification_metrics(results):

    total_claims = len(results)

    status_counts = Counter(
        result["status"]
        for result in results
    )

    supported = status_counts["supported"]
    unsupported = status_counts["unsupported"]
    contradicted = status_counts["contradicted"]
    conflicting = status_counts["conflicting"]

    if (
        supported + unsupported
        + contradicted + conflicting
        != total_claims
    ):
        raise ValueError(
            "Unknown claim verification status"
        )

    # Citation metrics

    total_citations = sum(
        len(result["cited_evidence_ids"])
        for result in results
    )

    invalid_citations = sum(
        len(result["invalid_evidence_ids"])
        for result in results
    )

    uncited_claims = sum(
        not result["cited_evidence_ids"]
        for result in results
    )

    # Evidence filtering metrics

    total_candidates = sum(
        result["total_candidates"]
        for result in results
    )

    total_verified = sum(
        result["total_verified"]
        for result in results
    )

    total_filtered = sum(
        len(result["filtered_evidence"])
        for result in results
    )

    if total_candidates != (
        total_verified + total_filtered
    ):
        raise ValueError(
            "Evidence comparison count mismatch"
        )

    metrics = {

        "total_claims": total_claims,

        "supported_claims": supported,
        "unsupported_claims": unsupported,
        "contradicted_claims": contradicted,
        "conflicting_claims": conflicting,

        "supported_claim_rate":
            calculate_rate(supported, total_claims),

        "unsupported_claim_rate":
            calculate_rate(unsupported, total_claims),

        "contradicted_claim_rate":
            calculate_rate(contradicted, total_claims),

        "conflicting_claim_rate":
            calculate_rate(conflicting, total_claims),

        "evidence_grounding_failure_rate":
            calculate_rate(
                unsupported + contradicted + conflicting,
                total_claims
            ),

        "total_citations": total_citations,
        "invalid_citations": invalid_citations,

        "invalid_citation_rate":
            calculate_rate(
                invalid_citations,
                total_citations
            ),

        "uncited_claims": uncited_claims,

        "uncited_claim_rate":
            calculate_rate(
                uncited_claims,
                total_claims
            ),

        "total_candidate_evidence": total_candidates,

        "total_verified_evidence": total_verified,

        "total_filtered_evidence": total_filtered,

        "evidence_filtering_rate":
            calculate_rate(
                total_filtered,
                total_candidates
            )
    }

    return metrics


def print_metrics(metrics):

    print("\n--- VERIFICATION METRICS ---")

    for key, value in metrics.items():

        label = key.replace("_", " ").title()

        if value is None:

            print(f"{label}: N/A")

        elif key.endswith("_rate"):

            print(f"{label}: {value:.2f}%")

        else:

            print(f"{label}: {value}")
