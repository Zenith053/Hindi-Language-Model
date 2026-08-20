"""
IIT Bombay Hindi monolingual data — two sources, since the naming is
easy to mix up:

1. cfilt/iitb-english-hindi  -> this is the PARALLEL corpus (en-hi pairs).
   We extract just the Hindi side as monolingual text.
2. cfilt/IITB-IndicMonoDoc   -> this IS a genuine monolingual corpus,
   document-level, and covers 22 Indian languages including Hindi AND
   Maithili -- useful for both your models from one source.

Run in Colab (this sandbox cannot reach huggingface.co).
"""

import os
from datasets import load_dataset

OUT_DIR = "hindi_data/iitb"
os.makedirs(OUT_DIR, exist_ok=True)  # create dir tree, no error if it already exists


def extract_hindi_from_parallel_corpus():
    """Source 1: pull just the Hindi side of the en-hi parallel corpus."""
    print("Loading cfilt/iitb-english-hindi (parallel corpus)...")
    ds = load_dataset("cfilt/iitb-english-hindi")

    out_path = os.path.join(OUT_DIR, "iitb_parallel_hindi_side.txt")  # os.path.join for portable path
    total_words = 0
    with open(out_path, "w", encoding="utf-8") as f:  # write mode, explicit UTF-8 for Devanagari
        for split in ds:  # iterating a DatasetDict yields its split names
            for example in ds[split]:
                hi_text = example["translation"]["hi"]  # nested dict access for the Hindi side
                if hi_text and hi_text.strip():
                    f.write(hi_text.strip() + "\n")
                    total_words += len(hi_text.split())

    print(f"[Source 1] Hindi-side extraction done: {total_words:,} words "
          f"-> {out_path}")
    return total_words


def download_indicmonodoc(lang_code: str, out_name: str):
    """Source 2: IITB-IndicMonoDoc, genuine monolingual, document-level.
    lang_code: check exact split/config naming once loaded -- HF dataset
    configs vary; this attempts the common patterns."""
    print(f"Loading cfilt/IITB-IndicMonoDoc for {lang_code}...")
    try:
        ds = load_dataset("cfilt/IITB-IndicMonoDoc", lang_code, streaming=True)  # streaming avoids full download
    except Exception as e:  # broad catch: fall back if this config name doesn't exist
        print(f"  Config-based load failed ({e}); trying default config "
              f"with split filter instead.")
        ds = load_dataset("cfilt/IITB-IndicMonoDoc", streaming=True)

    out_path = os.path.join(OUT_DIR, out_name)
    total_words = 0
    with open(out_path, "w", encoding="utf-8") as f:
        split_name = "train" if "train" in ds else list(ds.keys())[0]  # inline conditional fallback
        for example in ds[split_name]:
            text = example.get("text", "")  # .get() with default avoids KeyError
            if text and text.strip():
                f.write(text.strip() + "\n")
                total_words += len(text.split())

    print(f"[Source 2: {lang_code}] {total_words:,} words -> {out_path}")
    return total_words


if __name__ == "__main__":
    # Source 1: Hindi side of parallel corpus
    # hindi_parallel_words = extract_hindi_from_parallel_corpus()

    # Source 2: genuine monolingual, both languages from one dataset
    hindi_mono_words = download_indicmonodoc("hin", "iitb_monodoc_hindi.txt")
    maithili_mono_words = download_indicmonodoc("mai", "iitb_monodoc_maithili.txt")

    print("\n--- SUMMARY ---")
    # print(f"Hindi (parallel-corpus side): {hindi_parallel_words:,} words")
    print(f"Hindi (IndicMonoDoc):         {hindi_mono_words:,} words")
    print(f"Maithili (IndicMonoDoc):      {maithili_mono_words:,} words")