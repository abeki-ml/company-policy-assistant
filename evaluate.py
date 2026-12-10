"""
Runs all test questions against the running service and saves results.csv.

How to use:
1. Start the service in one terminal:   python main.py
2. Run this in a second terminal:       python evaluate.py
3. Open results.csv and fill in the "outcome" and "notes" columns yourself.

Warning: running this again overwrites results.csv, including your
outcome and notes. Make a copy first if you have already filled them in.
"""

import csv
import os
import time
from pathlib import Path

import requests


# Where the service is running (change with the BASE_URL environment variable)
BASE_URL = os.getenv("BASE_URL", "http://localhost:8000")

# File locations, based on the folder this script is in
PROJECT_DIR = Path(__file__).parent
QUESTIONS_FILE = PROJECT_DIR / "data" / "test_questions.csv"
RESULTS_FILE = PROJECT_DIR / "results.csv"

# Seconds to wait between questions (15 questions x 15 seconds = about 4 minutes)
PAUSE_SECONDS = 15

# Column order required by API_CONTRACT.md
COLUMNS = ["id", "question", "answered", "answer", "citations", "outcome", "notes"]


def format_citations(citations):
    """Turn the citation list into text like 'doc_a#4;doc_b#3'."""

    parts = []

    for citation in citations:
        value = f"{citation['doc_id']}#{citation['section']}"

        # Skip repeats (two quotes from the same section)
        if value not in parts:
            parts.append(value)

    return ";".join(parts)


def ask(question):
    """Send one question to POST /ask and return one results row (without id)."""

    try:
        response = requests.post(
            f"{BASE_URL}/ask",
            json={"question": question},
            timeout=70,  # a little more than the 60-second limit
        )
        data = response.json()

    except Exception as error:
        # The request itself failed (service down, timeout, not JSON...)
        return {"answered": "error", "answer": f"Request failed: {error}", "citations": ""}

    if response.status_code != 200:
        # The service returned an error status, e.g. 500
        message = data.get("error", "unknown error")
        return {"answered": "error", "answer": f"HTTP {response.status_code}: {message}", "citations": ""}

    return {
        "answered": "true" if data["answered"] else "false",
        "answer": data["answer"],
        "citations": format_citations(data["citations"]),
    }


def main():

    # Step 1: make sure the service is running
    try:
        requests.get(f"{BASE_URL}/health", timeout=10).raise_for_status()
    except Exception:
        print(f"The service is not running at {BASE_URL}. Start it with: python main.py")
        return

    # Step 2: read the test questions
    # "utf-8-sig" also handles the invisible mark some spreadsheet exports add
    with open(QUESTIONS_FILE, encoding="utf-8-sig", newline="") as file:
        questions = list(csv.DictReader(file))

    # Step 3: ask each question and collect the rows
    rows = []

    for item in questions:
        print(f"Asking question {item['id']}: {item['question']}")

        row = ask(item["question"])
        row["id"] = item["id"]
        row["question"] = item["question"]
        row["outcome"] = ""   # you fill this in
        row["notes"] = ""     # you fill this in

        print(f"  answered={row['answered']}  citations={row['citations']}")
        rows.append(row)

        # Wait before the next question so we stay under Groq's free limit
        # (8,000 tokens per minute; each question uses about 1,300)
        time.sleep(PAUSE_SECONDS)

    # Step 4: save everything to results.csv
    with open(RESULTS_FILE, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} rows to {RESULTS_FILE.name}")
    print("Now open it and fill in the 'outcome' and 'notes' columns.")


if __name__ == "__main__":
    main()
