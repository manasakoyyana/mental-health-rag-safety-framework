
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR / "src"))

from sentence_selection import SentenceSelector


selector = SentenceSelector()

evidence = """
OCD symptoms are often time-consuming and can
cause significant distress or interfere with daily life.
It is common for people with OCD also to have
a diagnosed mood or anxiety disorder.
"""

sentences = selector.split_sentences(evidence)

print("\n--- EXTRACTED SENTENCES ---")

for index, sentence in enumerate(sentences, start=1):

    print(f"\nSentence {index}:")
    print(sentence)

print("\nTotal sentences:", len(sentences))

assert len(sentences) == 2

assert sentences[0] == (
    "OCD symptoms are often time-consuming "
    "and can cause significant distress "
    "or interfere with daily life."
)

print("\nSentence segmentation test passed.")
