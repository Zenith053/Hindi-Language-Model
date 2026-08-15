"""
Measure total words collected from navmithila.com so far -- sums the word
count across every per-article .txt file under dataset/collected/navmithila/
(the manifest.csv already has a words column per URL, but this reads the
files directly so it stays correct even if the manifest and files drift).

Run with the project venv (works from any cwd -- input is anchored to
../dataset/collected/navmithila/, not to this script's own location):
    myenv/bin/python maithili/scripts/measure_navmithila_words.py
"""

import json
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(SCRIPT_DIR, "..", "dataset", "collected", "navmithila")
STATS_PATH = os.path.join(SRC_DIR, "word_count_stats.json")


def main():
    if not os.path.isdir(SRC_DIR):
        print(f"Not found: {SRC_DIR}")
        print("Run navmithila_archive.py first.")
        return

    article_files = sorted(
        f for f in os.listdir(SRC_DIR) if f.endswith(".txt")
    )

    total_words = 0
    for fname in article_files:
        with open(os.path.join(SRC_DIR, fname), encoding="utf-8") as f:
            total_words += len(f.read().split())

    stats = {
        "source": "navmithila.com",
        "article_count": len(article_files),
        "total_words": total_words,
    }
    with open(STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"\nStats saved to: {STATS_PATH}")


if __name__ == "__main__":
    main()
