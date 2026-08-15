"""
Inspect cfilt/IITB-IndicMonoDoc's real structure before extracting anything.
Run this FIRST -- the earlier script guessed config names ('hin'/'mai') and
was wrong (only 'default' config exists), which is why it silently wrote 0 words.
"""

from datasets import load_dataset

print("Loading with default config...")
ds = load_dataset("cfilt/IITB-IndicMonoDoc")

print("\n--- DATASET OBJECT ---")
print(ds)

print("\n--- SPLITS ---")
for split_name in ds:
    print(f"  {split_name}: {len(ds[split_name])} rows")

# Grab the first split to inspect columns/features
first_split = list(ds.keys())[0]
print(f"\n--- FEATURES ({first_split}) ---")
print(ds[first_split].features)

print(f"\n--- FIRST 3 EXAMPLES ({first_split}) ---")
for i in range(min(3, len(ds[first_split]))):
    print(ds[first_split][i])
    print("---")

# If there's a language-like column, show its unique values so we know
# what to filter on (e.g. 'hin', 'hi', 'Hindi', etc.)
example = ds[first_split][0]
for key in example:
    if "lang" in key.lower():
        print(f"\n--- UNIQUE VALUES IN '{key}' (first 2000 rows sampled) ---")
        sample = ds[first_split].select(range(min(2000, len(ds[first_split]))))
        unique_langs = set(sample[key])
        print(unique_langs)