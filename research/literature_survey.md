## Paper 1: RAGTruth

**Title:** RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models

**Authors:** Cheng Niu et al.

**Publication:** ACL 2024

**Problem Statement:** Retrieval-augmented language models can generate unsupported or contradictory information despite having access to external evidence.

**Methodology:** Development of a human-annotated hallucination corpus and comparative evaluation of hallucination detection methods.

**Dataset:** RAGTruth, containing 17,790 generated responses.

**Findings:** Dedicated hallucination detection models can improve the identification and mitigation of hallucinated content.

**Limitation:** The dataset is general-purpose and does not specifically address mental health response safety.

**Relevance to Proposed System:** Provides a foundation for hallucination detection, benchmark evaluation and evidence verification in RAG-based systems.

**Reference:** https://arxiv.org/abs/2401.00396

## Paper 2: AlignScore

**Title:** AlignScore: Evaluating Factual Consistency with a Unified Alignment Function

**Authors:** Yuheng Zha, Yichi Yang, Ruichen Li and Zhiting Hu.

**Publication:** ACL 2023

**Problem Statement:** Existing factual consistency metrics struggle to generalize across different text generation tasks.

**Methodology:** A unified information alignment model trained using seven NLP task categories.

**Dataset:** 4.7 million training examples and 22 evaluation datasets.

**Findings:** AlignScore demonstrated strong factual consistency evaluation performance across diverse benchmarks.

**Limitation from Proposed Project Perspective:** Information alignment alone does not establish mental health-specific safety or clinical appropriateness.

**Relevance to Proposed System:** Provides an additional approach for evaluating consistency between retrieved evidence and generated mental health responses.

**Reference:** https://arxiv.org/abs/2305.16739

## Paper 3: Provenance

**Title:** Provenance: A Light-weight Fact-checker for Retrieval Augmented LLM Generation Output

**Authors:** Hithesh Sankararaman et al.

**Publication:** EMNLP 2024, Industry Track.

**Problem Statement:** Retrieval-augmented language models can produce factually unsupported responses.

**Methodology:** Lightweight NLI-based factuality scoring and threshold-based verification of generated outputs against retrieved context.

**Findings:** The proposed approach demonstrated strong ROC-AUC performance across multiple open-source datasets while avoiding large language model fine-tuning.

**Limitation from Proposed Project Perspective:** Mental health-specific safety and clinical appropriateness require additional verification and evaluation.

**Relevance to Proposed System:** Provides a methodological foundation for NLI-based hallucination detection and evidence verification.

**Reference:** https://aclanthology.org/2024.emnlp-industry.97/