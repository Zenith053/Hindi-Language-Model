"""
Synthetic comparative/transitive reasoning dataset generator for the Nepali
reasoning-finetuning task (Phase 3, assignment section 3.1). Fully
programmatic, independently authored Nepali vocabulary and templates (not
translated from Hindi) -- no downloaded/external data anywhere. Independent
of hindi/reasoning/generate_reasoning_hindi.py -- no shared code or data.

Same three task types and anti-leakage design as the Hindi side (see that
script's docstring for the full rationale):
  pairwise               -- 2 entities, 1 numeric fact each.
  transitive_superlative -- 3 entities, 2 chained relational facts, asks
                             tallest/shortest-style.
  transitive_endpoint    -- same chain, asks about the two non-adjacent
                             entities, forcing chaining through the middle one.

Anti-leakage: disjoint name pools per split, one comparator word per
attribute held out for test only, a 4th sentence structure (S4,
question-first) used only in test_novel_structure (pairwise only, never
seen in train/val). Mention order randomized independent of magnitude.

Nepali grammar note: unlike Hindi's gendered postpositions (की/का), Nepali's
possessive marker "को" is invariant regardless of the possessed noun's
gender, and the relative pronoun "जसको" ("whose") is likewise invariant --
so this script doesn't need the per-attribute gender tagging Hindi's does.

Output: nepali/reasoning/dataset/{train,val,test_seen,test_novel_structure}.jsonl
        nepali/reasoning/dataset/reasoning_manifest.json
"""

import json
import os
import random

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "dataset")
SEED = 0

TARGET_COUNTS = {"train": 2000, "val": 300, "test_seen": 400, "test_novel_structure": 150}
TASK_TYPES = ["pairwise", "transitive_superlative", "transitive_endpoint"]

# person names (height/age) and object names (price/weight) -- separate pools,
# a price/weight fact about a person reads oddly in Nepali just as in Hindi
PERSON_NAMES = [
    "राम", "श्याम", "हरि", "गोपाल", "कृष्ण", "विष्णु", "महेश", "दिनेश", "सुरेश", "रमेश",
    "गणेश", "नरेश", "उमेश", "प्रकाश", "आकाश", "विकास", "अनिल", "सुनील", "कपिल", "अमित",
    "रोहित", "मोहन", "सोहन", "विजय", "अजय", "संजय", "प्रदीप", "प्रताप", "बिनोद", "प्रमोद",
    "गोविन्द", "मुकुन्द", "आनन्द", "सूरज", "चेतन", "रोहन", "कबिर", "आदित्य", "उदय", "कमल",
    "विमल", "निर्मल", "सुशील", "राजिव", "सन्जिव", "मनोज", "मनिष", "बिशाल", "बिराट", "बरुण",
    "यश", "तरुण", "तुषार", "हर्ष", "दिपक", "नबिन", "प्रबिन", "बल्लभ", "भुपेश", "हितेश",
    "गिरिश", "हरिश", "सतिश", "सन्तोष", "पदम", "धन बहादुर", "कृष्ण बहादुर", "टेक बहादुर", "गोरे", "लाल बहादुर",
    "सीता", "गीता", "रीता", "मीता", "सुनीता", "अनिता", "ममता", "कविता", "ललिता", "सरिता",
    "स्मिता", "प्रीति", "ज्योति", "अर्पिता", "अंकिता", "लक्ष्मी", "सरस्वती", "पार्वती", "दुर्गा", "राधा",
    "मीरा", "प्रिया", "दिव्या", "माया", "काव्या", "अदिति", "अनुष्का", "स्नेहा", "नेहा", "रेखा",
    "सपना", "पूजा", "पूनम", "चन्द्रकला", "सुधा", "उषा", "यशोदा", "कमला", "विमला", "निर्मला",
    "शोभा", "शान्ति", "गायत्री", "सावित्री", "तुलसी", "वन्दना", "अर्चना", "रचना", "इन्दिरा", "सुनिता",
]
OBJECT_NAMES = [
    "स्याउ", "आँप", "केरा", "सुन्तला", "किताब", "कलम", "झोला", "जुत्ता", "टोपी", "घडी",
    "मोबाइल", "साइकल", "कुर्सी", "टेबल", "तकिया", "कम्बल", "छाता", "थैलो", "पंखा", "लालटिन",
    "बाकस", "बक्सा", "डोको", "तौलिया", "साबुन", "ऐना", "सुरुवाल", "साडी", "स्वेटर", "चस्मा",
    "पर्स", "औंठी", "माला", "चुरा", "झुलुङ्गे", "पुतली", "बोतल", "थाल", "गिलास", "चक्कु",
]

# each attribute: person/object pool, noun (primary+synonym), unit, numeric range,
# comparator (primary+heldout). Nepali's "को" possessive is invariant -- no gender field needed.
ATTRIBUTES = {
    "height": {"pool": "person", "noun_primary": "उचाइ", "noun_synonym": "कद",
               "unit": "सेमी", "range": (120, 200),
               "comparator_primary": "अग्लो", "comparator_heldout": "उच्च"},
    "age": {"pool": "person", "noun_primary": "उमेर", "noun_synonym": "आयु",
            "unit": "वर्ष", "range": (5, 90),
            "comparator_primary": "ठूलो", "comparator_heldout": "जेठो"},
    "price": {"pool": "object", "noun_primary": "मूल्य", "noun_synonym": "दाम",
              "unit": "रुपैयाँ", "range": (20, 5000),
              "comparator_primary": "महँगो", "comparator_heldout": "मूल्यवान"},
    "weight": {"pool": "object", "noun_primary": "वजन", "noun_synonym": "तौल",
               "unit": "किलो", "range": (1, 150),
               "comparator_primary": "गह्रुँगो", "comparator_heldout": "भारी"},
}


def split_name_pool(names: list, rng: random.Random) -> dict:
    """Shuffles then slices a name pool 70/15/15 -- a name in one split never appears in another."""
    pool = list(names)
    rng.shuffle(pool)
    n = len(pool)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    return {"train": pool[:n_train], "val": pool[n_train:n_train + n_val], "test": pool[n_train + n_val:]}


def render_numeric_fact(name: str, value: int, attr: dict, synonym: bool) -> str:
    noun = attr["noun_synonym"] if synonym else attr["noun_primary"]
    return f"{name}को {noun} {value} {attr['unit']} छ"


def gen_pairwise(rng: random.Random, names_pool: list, structure: str, comparator_word: str, attr_name: str) -> dict:
    attr = ATTRIBUTES[attr_name]
    lo, hi = attr["range"]
    name_a, name_b = rng.sample(names_pool, 2)
    val_a = rng.randint(lo, hi)
    if rng.random() < 0.10:  # ~10% ties, answered "बराबर"
        val_b = val_a
    else:
        val_b = rng.randint(lo, hi)
        while val_b == val_a:
            val_b = rng.randint(lo, hi)

    if rng.random() < 0.5:  # randomize mention order independent of magnitude
        n1, v1, n2, v2 = name_a, val_a, name_b, val_b
    else:
        n1, v1, n2, v2 = name_b, val_b, name_a, val_a

    synonym = structure == "S3"
    fact1 = render_numeric_fact(n1, v1, attr, synonym)
    fact2 = render_numeric_fact(n2, v2, attr, synonym)
    question = f"{n1} र {n2} मध्ये को बढी {comparator_word} छ?"

    if structure == "S2":
        prompt = f"{fact1}। {fact2}। {question}"
    elif structure == "S4":
        noun = attr["noun_primary"]
        prompt = (f"यीमध्ये को बढी {comparator_word} छ — {n1}, जसको {noun} {v1} {attr['unit']} छ, "
                  f"कि {n2}, जसको {noun} {v2} {attr['unit']} छ?")
    else:  # S1 and S3 share the same combined-sentence shape; S3 differs only via the synonym noun above
        prompt = f"{fact1} र {fact2}। {question}"

    answer = "बराबर" if v1 == v2 else (n1 if v1 > v2 else n2)
    return {"prompt": prompt, "answer": answer, "task_type": "pairwise", "attribute": attr_name, "structure": structure}


def render_relation(bigger: str, smaller: str, comparator_word: str, rng: random.Random) -> str:
    if rng.random() < 0.5:
        return f"{bigger} {smaller}भन्दा {comparator_word} छ"
    return f"{smaller} {bigger}भन्दा कम {comparator_word} छ"


def gen_transitive(rng: random.Random, names_pool: list, structure: str, comparator_word: str, endpoint: bool, attr_name: str) -> dict:
    e1, e2, e3 = rng.sample(names_pool, 3)  # fixed true rank by construction: e1 > e2 > e3

    fact1 = render_relation(e1, e2, comparator_word, rng)
    fact2 = render_relation(e2, e3, comparator_word, rng)
    if structure == "S1":
        facts = f"{fact1} र {fact2}।"
    elif structure == "S2":
        facts = f"{fact1}। {fact2}।"
    else:  # S3: distinct connector phrasing (these relational facts have no noun to substitute a synonym into)
        facts = f"पहिले त {fact1}, भने {fact2}।"

    if endpoint:
        ends = [e1, e3]
        rng.shuffle(ends)
        question = f"{ends[0]} र {ends[1]} मध्ये को बढी {comparator_word} हो?"
        answer = e1  # true by construction: e1 > e2 > e3, regardless of question mention order
        task_type = "transitive_endpoint"
    else:
        ask_max = rng.random() < 0.5
        question = f"यी तीनमध्ये सबैभन्दा {comparator_word if ask_max else 'कम ' + comparator_word} को हो?"
        answer = e1 if ask_max else e3
        task_type = "transitive_superlative"

    return {"prompt": f"{facts} {question}", "answer": answer, "task_type": task_type,
            "attribute": attr_name, "structure": structure}


def generate_split(split: str, count: int, name_pools: dict, rng: random.Random, allow_novel_structure: bool) -> list:
    examples, seen_prompts = [], set()
    is_test = split in ("test_seen", "test_novel_structure")
    attempts, max_attempts = 0, count * 20
    while len(examples) < count and attempts < max_attempts:
        attempts += 1
        attr_name = rng.choice(list(ATTRIBUTES))
        attr = ATTRIBUTES[attr_name]
        pool_key = "test" if is_test else split
        names_pool = name_pools[attr["pool"]][pool_key]
        comparator_word = attr["comparator_heldout"] if (is_test and rng.random() < 0.5) else attr["comparator_primary"]

        if allow_novel_structure:
            ex = gen_pairwise(rng, names_pool, "S4", comparator_word, attr_name)
        else:
            structure = rng.choice(["S1", "S2", "S3"])
            task_type = rng.choice(TASK_TYPES)
            if task_type == "pairwise":
                ex = gen_pairwise(rng, names_pool, structure, comparator_word, attr_name)
            elif task_type == "transitive_superlative":
                ex = gen_transitive(rng, names_pool, structure, comparator_word, endpoint=False, attr_name=attr_name)
            else:
                ex = gen_transitive(rng, names_pool, structure, comparator_word, endpoint=True, attr_name=attr_name)

        if ex["prompt"] in seen_prompts:
            continue
        seen_prompts.add(ex["prompt"])
        examples.append(ex)
    return examples


def main():
    rng = random.Random(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)

    name_pools = {
        "person": split_name_pool(PERSON_NAMES, rng),
        "object": split_name_pool(OBJECT_NAMES, rng),
    }

    manifest = {"language": "nepali", "seed": SEED, "splits": {}, "name_pools": name_pools,
                "held_out_comparators": {k: v["comparator_heldout"] for k, v in ATTRIBUTES.items()}}

    for split, count in TARGET_COUNTS.items():
        examples = generate_split(split, count, name_pools, rng, allow_novel_structure=(split == "test_novel_structure"))
        out_path = os.path.join(OUT_DIR, f"{split}.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for ex in examples:
                f.write(json.dumps({"prompt": ex["prompt"], "answer": ex["answer"]}, ensure_ascii=False) + "\n")

        task_counts = {}
        for ex in examples:
            task_counts[ex["task_type"]] = task_counts.get(ex["task_type"], 0) + 1
        manifest["splits"][split] = {"count": len(examples), "by_task_type": task_counts, "path": out_path}
        print(f"{split}: wrote {len(examples)} examples -> {out_path} ({task_counts})")

    manifest_path = os.path.join(OUT_DIR, "reasoning_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"wrote {manifest_path}")


if __name__ == "__main__":
    main()
