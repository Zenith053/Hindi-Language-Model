from datasets import load_dataset

ds = load_dataset("ai4bharat/IndicCorpV2", "indiccorp_v2",
                   data_dir="data/mai_Deva", split="train", streaming=True)
example = next(iter(ds))
print(example.keys())
print(example["text"][:300])