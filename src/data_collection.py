
import requests
from bs4 import BeautifulSoup
import json
from pathlib import Path
from datetime import datetime, timezone
import time
import logging
from urllib.robotparser import RobotFileParser
from urllib.parse import urlsplit

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"

USER_AGENT = "MentalHealthResearchPrototype/1.0"


TOPICS = {
    "depression": "depression",
    "anxiety": "anxiety-disorders",
    "bipolar_disorder": "bipolar-disorder",
    "ocd": "obsessive-compulsive-disorder-ocd",
    "ptsd": "post-traumatic-stress-disorder-ptsd",
    "schizophrenia": "schizophrenia",
    "panic_disorder": "panic-disorder",
    "social_anxiety": "social-anxiety-disorder",
    "eating_disorders": "eating-disorders",
    "adhd": "attention-deficit-hyperactivity-disorder-adhd",
    "autism": "autism-spectrum-disorders-asd",
    "suicide_prevention": "suicide-prevention",
    "mental_health_medications": "mental-health-medications",
    "psychotherapies": "psychotherapies",
    "borderline_personality": "borderline-personality-disorder",
    "child_mental_health": "child-and-adolescent-mental-health",
    "men_mental_health": "men-and-mental-health",
    "women_mental_health": "women-and-mental-health",
    "seasonal_depression": "seasonal-affective-disorder",
    "stress": "stress"
}

SOURCES = [
    {
        "source": "nimh",
        "topic": topic,
        "url": f"https://www.nimh.nih.gov/health/topics/{slug}"
    }
    for topic, slug in TOPICS.items()
]



def collection_allowed(url):
    parts = urlsplit(url)
    robots = RobotFileParser()
    robots.set_url(
        f"{parts.scheme}://{parts.netloc}/robots.txt"
    )

    try:
        robots.read()
        return robots.can_fetch(USER_AGENT, url)
    except Exception:
        return False


def collect_data(source):

    url = source["url"]

    try:
        if not collection_allowed(url):
            logging.warning(f"Collection not permitted: {url}")
            return None

        response = requests.get(
            url,
            headers={"User-Agent": USER_AGENT},
            timeout=30
        )

        response.raise_for_status()

        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )

        # Extract main content
        main = soup.find("main") or soup.find("article")

        if main is None:
            raise ValueError("Main content not found")

        # Remove unnecessary elements
        for tag in main.find_all([
            "script", "style", "nav",
            "footer", "header", "aside"
        ]):
            tag.decompose()

        text = main.get_text(
            separator="\n",
            strip=True
        )

        if len(text.split()) < 100:
            raise ValueError("Insufficient extracted content")

        document = {
            "source": source["source"],
            "topic": source["topic"],
            "title": soup.title.get_text(strip=True)
                     if soup.title else source["topic"],
            "url": response.url,
            "collected_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "word_count": len(text.split()),
            "content": text
        }

        return document

    except Exception as e:
        logging.error(f"Failed to collect {url}: {e}")
        return None


def save_document(document):

    folder = DATA_DIR / document["source"]
    folder.mkdir(parents=True, exist_ok=True)

    file_path = folder / f"{document['topic']}.json"

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(
            document,
            file,
            indent=4,
            ensure_ascii=False
        )

    logging.info(f"Saved: {file_path}")


def main():

    successful = 0
    skipped = 0
    failed = 0

    for source in SOURCES:

        file_path = (
            DATA_DIR
            / source["source"]
            / f"{source['topic']}.json"
        )

        if file_path.exists():
            logging.info(f"Already exists: {file_path.name}")
            skipped += 1
            continue

        document = collect_data(source)

        if document:
            save_document(document)
            successful += 1
        else:
            failed += 1

        time.sleep(3)

    logging.info(f"New documents: {successful}")
    logging.info(f"Skipped documents: {skipped}")
    logging.info(f"Failed documents: {failed}")



if __name__ == "__main__":
    main()
