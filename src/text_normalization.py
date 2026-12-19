
import re
import unicodedata


def normalize_text(text):

    text = unicodedata.normalize("NFC", text)

    replacements = {
        "\u2010": "-",
        "\u2011": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a0": " ",
        "\u202f": " "
    }

    for old, new in replacements.items():

        text = text.replace(old, new)

    text = re.sub(r"\s+", " ", text)

    return text.strip()
