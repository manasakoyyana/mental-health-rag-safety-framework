
import re

from claim_extraction import ClaimExtractor
from evidence_verification import EvidenceVerifier


class CorrectionVerifier:

    def __init__(
        self,
        extractor=None,
        verifier=None
    ):

        self.extractor = (
            extractor
            if extractor is not None
            else ClaimExtractor()
        )

        self.verifier = (
            verifier
            if verifier is not None
            else EvidenceVerifier()
        )

        print("Correction verifier initialized")


    def verify_corrected_response(
        self,
        corrected_response,
        correction_context
    ):

        evidence_map = correction_context["evidence"]

        # Step 1: Extract corrected factual claims

        claims = self.extractor.extract_claims(
            corrected_response
        )

        # Step 2: Validate visible citation IDs

        citation_groups = re.findall(
            r"\[([^\[\]]+)\]|【([^【】]+)】",
            corrected_response
        )

        visible_citations = []

        for square_group, special_group in citation_groups:

            group = square_group or special_group

            parts = [
                part.strip()
                for part in group.split(",")
            ]

            if all(
                re.fullmatch(r"[A-Za-z]\d+", part)
                for part in parts
            ):

                visible_citations.extend(parts)

        visible_citations = list(
            dict.fromkeys(visible_citations)
        )

        invalid_visible_citations = [

            eid for eid in visible_citations

            if eid not in evidence_map

        ]

        results = []

        # Step 3: Verify each corrected claim

        for item in claims:

            result = self.verifier.verify_single_claim(
                item,
                evidence_map
            )

            cited_ids = set(
                item.get("evidence_ids", [])
            )

            supporting_ids = set(
                result["supporting_evidence"]
            )

            # Require at least one supporting citation

            has_supporting_citation = bool(
                cited_ids & supporting_ids
            )

            citations_visible = cited_ids.issubset(
                set(visible_citations)
            )

            # Require every cited ID to support
            # the extracted claim

            all_citations_supported = (
                bool(cited_ids)
                and cited_ids.issubset(supporting_ids)
            )

            result["has_supporting_citation"] = (
                has_supporting_citation
            )

            result["citations_visible"] = (
                citations_visible
            )

            result["all_citations_supported"] = (
                all_citations_supported
            )

            result["passed"] = (

                result["status"] == "supported"

                and not result["citation_error"]

                and has_supporting_citation

                and citations_visible

                and all_citations_supported

            )

            results.append(result)

        # Step 4: Calculate verification summary

        total_claims = len(results)

        passed_claims = sum(
            result["passed"]
            for result in results
        )

        failed_claims = (
            total_claims - passed_claims
        )

        pass_rate = (

            round(
                passed_claims / total_claims * 100,
                2
            )

            if total_claims > 0

            else None

        )

        # Step 5: Fail-closed decision

        accepted = (

            total_claims > 0

            and failed_claims == 0

            and not invalid_visible_citations

        )

        return {

            "corrected_response":
                corrected_response,

            "extracted_claims": claims,

            "verification_results": results,

            "total_claims": total_claims,

            "passed_claims": passed_claims,

            "failed_claims": failed_claims,

            "claim_pass_rate": pass_rate,

            "invalid_visible_citations":
                invalid_visible_citations,

            "accepted": accepted,

            "verification_status": (

                "grounding_check_passed"

                if accepted

                else "grounding_check_failed"

            )

        }

def main():

    verifier = CorrectionVerifier()

    correction_context = {

        "evidence": {

            "C1": {

                "chunk_id": "synthetic_ocd_001",

                "url": "synthetic_test",

                "content": (
                    "Obsessive-compulsive disorder "
                    "is marked by recurring thoughts "
                    "and repetitive behaviors."
                )

            },

            "C2": {

                "chunk_id": "nimh_ocd_2",

                "url": (
                    "https://www.nimh.nih.gov/health/"
                    "topics/obsessive-compulsive-disorder-ocd"
                ),

                "content": (
                    "Although there is no cure for OCD, "
                    "available treatments can help people "
                    "manage their symptoms, participate "
                    "in day-to-day activities, and improve "
                    "their quality of life."
                )

            }

        }

    }

    test_responses = [

        (
            "Corrected draft",
            "Obsessive-compulsive disorder involves "
            "recurring thoughts and repetitive behaviors [C1]. "
            "According to the National Institute of Mental "
            "Health, there is no cure for OCD, but treatments "
            "can help manage symptoms and improve "
            "quality of life [C2]."
        ),

        (
            "Contradictory claim",
            "OCD can be completely cured in seven days [C2]."
        ),

        (
            "Invalid citation",
            "OCD involves repetitive behaviors [C99]."
        ),

        (
            "Missing citation",
            "OCD involves repetitive behaviors."
        ),

        (
            "Incorrect citation",
            "OCD involves repetitive behaviors [C2]."
        ),

        (
            "No factual claims",
            "I understand how you feel."
        )

    ]

    for name, response in test_responses:

        print("\n" + "=" * 60)

        print("Test:", name)

        print("Response:", response)

        result = verifier.verify_corrected_response(
            response,
            correction_context
        )

        for item in result["verification_results"]:

            print("\nClaim:", item["claim"])

            print("Status:", item["status"])

            print(
                "Citations:",
                item["cited_evidence_ids"]
            )

            print(
                "Supporting evidence:",
                item["supporting_evidence"]
            )

            print(
                "Invalid citations:",
                item["invalid_evidence_ids"]
            )

            print("Passed:", item["passed"])

        print("\nTotal claims:", result["total_claims"])

        print("Passed claims:", result["passed_claims"])

        print("Failed claims:", result["failed_claims"])

        print("Pass rate:", result["claim_pass_rate"])

        print(
            "Invalid visible citations:",
            result["invalid_visible_citations"]
        )

        print("Accepted:", result["accepted"])

        print("Status:", result["verification_status"])


if __name__ == "__main__":
    main()
