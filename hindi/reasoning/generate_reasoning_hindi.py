"""
Synthetic comparative/transitive reasoning dataset generator for the Hindi
reasoning-finetuning task (Phase 3, assignment section 3.1). Fully
programmatic -- entity names, numeric values, and sentence renderings all
come from templates driven by a seeded RNG, no downloaded/external data
anywhere (the assignment explicitly forbids a downloaded benchmark as the
primary finetune set). Independent of
nepali/reasoning/generate_reasoning_nepali.py -- no shared code or data.

Three task types, ground truth always derived from the actually-sampled
values (never hardcoded), so label correctness follows from construction:
  pairwise               -- 2 entities, 1 numeric fact each ("A: 165cm, B:
                             178cm -- who is taller?"), mirrors the spec's
                             "heights, ages, prices" example style.
  transitive_superlative -- 3 entities, 2 chained *relational* facts ("A is
                             taller than B", "B is taller than C" -- no raw
                             numbers), asks who is tallest/shortest. Mirrors
                             the spec's literal "given A > B and B > C"
                             example style.
  transitive_endpoint    -- same relational chain, but asks specifically
                             about the two endpoints (A vs C), which are
                             never directly compared in the stated facts --
                             forces the model to chain through B.

Anti-leakage:
  - entity name pools are split disjointly across train/val/test (a name
    seen in train never appears in val or test).
  - one comparator-word variant per attribute is reserved for test only.
  - a 4th sentence structure (S4, question-first) is *never* used in
    train/val -- test is split into test_seen (structures S1-S3, ordinary
    held-out generalization) and test_novel_structure (S4, pairwise task
    only -- tests whether the model learned the comparison procedure itself
    or just pattern-matched one sentence shape).
  - within pairwise facts and within each transitive fact, which entity is
    mentioned first is randomized independently of which one has the larger
    value, so the model can't shortcut via mention position.

Output: hindi/reasoning/dataset/{train,val,test_seen,test_novel_structure}.jsonl
        (one {"prompt": ..., "answer": ...} per line)
        hindi/reasoning/dataset/reasoning_manifest.json
"""

import json
import os
import random

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "dataset")
SEED = 0

TARGET_COUNTS = {"train": 2000, "val": 300, "test_seen": 400, "test_novel_structure": 150}
TASK_TYPES = ["pairwise", "transitive_superlative", "transitive_endpoint"]

# -- entity name pools --------------------------------------------------
# "person" names (height/age) and "object" names (price/weight) are separate
# pools -- a price/weight fact about a person reads oddly in Hindi. No
# gender tagging needed: Hindi possessives agree with the *attribute* noun
# ("X ki ऊँचाई" / "X ka वज़न"), not with the entity name itself.
PERSON_NAMES = [
    "अर्जुन", "राम", "श्याम", "मोहन", "सोहन", "विजय", "अजय", "संजय", "राजेश", "सुरेश",
    "रमेश", "दिनेश", "महेश", "गणेश", "योगेश", "नरेश", "उमेश", "राकेश", "मुकेश", "लोकेश",
    "हितेश", "गिरीश", "प्रकाश", "आकाश", "विकास", "अनिल", "सुनील", "कपिल", "ललित", "अमित",
    "रोहित", "मोहित", "पुनीत", "सुमित", "अभिषेक", "अभिनव", "अनुराग", "अनुज", "विनय", "विशाल",
    "विराट", "वरुण", "वैभव", "यश", "युवराज", "तरुण", "तुषार", "हर्ष", "हिमांशु", "दीपक",
    "दीपेश", "नितिन", "नवीन", "प्रवीण", "प्रदीप", "प्रताप", "प्रमोद", "प्रसाद", "बलराम", "भूपेश",
    "मनोज", "मनीष", "महेन्द्र", "राजेन्द्र", "रवीन्द्र", "सुरेन्द्र", "वीरेन्द्र", "नरेन्द्र", "जितेन्द्र", "देवेन्द्र",
    "योगेन्द्र", "हरीश", "सतीश", "संतोष", "विनोद", "अरविंद", "गोविंद", "मुकुंद", "आनंद", "सूरज",
    "चेतन", "केतन", "रोहन", "सोहम", "कबीर", "आदित्य", "अभय", "उदय", "कुणाल", "कमल",
    "विमल", "निर्मल", "सुशील", "अखिलेश", "राजीव", "संजीव", "सीता", "गीता", "रीता", "मीता",
    "सुनीता", "अनीता", "ममता", "कविता", "ललिता", "सरिता", "स्मिता", "विनीता", "प्रीति", "ज्योति",
    "अर्पिता", "अंकिता", "निकिता", "लक्ष्मी", "सरस्वती", "पार्वती", "दुर्गा", "राधा", "मीरा", "प्रिया",
    "दिव्या", "माया", "काव्या", "आराध्या", "अदिति", "अनुष्का", "स्नेहा", "नेहा", "रेखा", "सपना",
    "स्वप्ना", "पूजा", "पूनम", "चांदनी", "सुधा", "उषा", "यशोदा", "कमला", "विमला", "निर्मला",
    "शोभा", "शांति", "गायत्री", "सावित्री", "कस्तूरी", "तुलसी", "वंदना", "अर्चना", "रचना", "आभा",
]
OBJECT_NAMES = [
    "सेब", "आम", "केला", "संतरा", "किताब", "कलम", "बैग", "जूता", "टोपी", "घड़ी",
    "मोबाइल", "साइकिल", "कुर्सी", "मेज़", "तकिया", "कंबल", "छाता", "थैला", "पंखा", "लालटेन",
    "डिब्बा", "बक्सा", "चादर", "तौलिया", "साबुन", "शीशा", "कुरता", "साड़ी", "स्वेटर", "चश्मा",
    "पर्स", "अंगूठी", "हार", "कंगन", "झूला", "गुड़िया", "बोतल", "प्लेट", "गिलास", "चाकू",
]

# postpositions (की/का) attach to the attribute noun, agreeing with *its*
# gender -- so one config entry covers every entity name using that attribute
ATTRIBUTES = {
    "height": {"pool": "person", "noun_primary": ("ऊँचाई", "की"), "noun_synonym": ("क़द", "का"),
               "unit": "सेमी", "range": (120, 200),
               "comparator_primary": "लंबा", "comparator_heldout": "ऊँचा"},
    "age": {"pool": "person", "noun_primary": ("उम्र", "की"), "noun_synonym": ("आयु", "की"),
            "unit": "वर्ष", "range": (5, 90),
            "comparator_primary": "बड़ा", "comparator_heldout": "उम्रदराज़"},
    "price": {"pool": "object", "noun_primary": ("कीमत", "की"), "noun_synonym": ("दाम", "का"),
              "unit": "रुपये", "range": (20, 5000),
              "comparator_primary": "महँगा", "comparator_heldout": "क़ीमती"},
    "weight": {"pool": "object", "noun_primary": ("वज़न", "का"), "noun_synonym": ("भार", "का"),
               "unit": "किलो", "range": (1, 150),
               "comparator_primary": "भारी", "comparator_heldout": "वज़नी"},
}


def split_name_pool(names: list, rng: random.Random) -> dict:
    """Shuffles then slices a name pool 70/15/15 -- a name in one split never
    appears in another, which is what makes held-out-name generalization
    meaningful rather than just a relabeling of the same fixed name set."""
    pool = list(names)
    rng.shuffle(pool)
    n = len(pool)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    return {"train": pool[:n_train], "val": pool[n_train:n_train + n_val], "test": pool[n_train + n_val:]}


def render_numeric_fact(name: str, value: int, attr: dict, synonym: bool) -> str:
    noun, postp = attr["noun_synonym"] if synonym else attr["noun_primary"]
    return f"{name} {postp} {noun} {value} {attr['unit']} है"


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

    # randomize which entity is mentioned first, independent of its value,
    # so "answer = first name mentioned" is never a viable shortcut
    if rng.random() < 0.5:
        n1, v1, n2, v2 = name_a, val_a, name_b, val_b
    else:
        n1, v1, n2, v2 = name_b, val_b, name_a, val_a

    synonym = structure == "S3"
    fact1 = render_numeric_fact(n1, v1, attr, synonym)
    fact2 = render_numeric_fact(n2, v2, attr, synonym)
    question = f"कौन {comparator_word} है?"

    if structure == "S2":
        prompt = f"{fact1}। {fact2}। {question}"
    elif structure == "S4":
        noun, postp = attr["noun_primary"]
        rel = "जिस" + postp  # postp is "की"/"का" -> "जिसकी"/"जिसका"
        prompt = (f"इनमें से कौन {comparator_word} है — {n1}, {rel} {noun} {v1} {attr['unit']} है, "
                  f"या {n2}, {rel} {noun} {v2} {attr['unit']} है?")
    else:  # S1 and S3 share the same combined-sentence shape; S3 differs only via the synonym noun above
        prompt = f"{fact1} और {fact2}। {question}"

    answer = "बराबर" if v1 == v2 else (n1 if v1 > v2 else n2)
    return {"prompt": prompt, "answer": answer, "task_type": "pairwise", "attribute": attr_name, "structure": structure}


def render_relation(bigger: str, smaller: str, comparator_word: str, rng: random.Random) -> str:
    # two logically-equivalent phrasings (direct vs negated-reverse) so which
    # entity is named first in a fact isn't a reliable magnitude signal
    if rng.random() < 0.5:
        return f"{bigger} {smaller} से {comparator_word} है"
    return f"{smaller} {bigger} से कम {comparator_word} है"


def gen_transitive(rng: random.Random, names_pool: list, structure: str, comparator_word: str, endpoint: bool, attr_name: str) -> dict:
    e1, e2, e3 = rng.sample(names_pool, 3)  # fixed true rank by construction: e1 > e2 > e3

    fact1 = render_relation(e1, e2, comparator_word, rng)
    fact2 = render_relation(e2, e3, comparator_word, rng)
    if structure == "S1":
        facts = f"{fact1} और {fact2}।"
    elif structure == "S2":
        facts = f"{fact1}। {fact2}।"
    else:  # S3: distinct connector phrasing instead of a lexical swap (these facts have no noun to substitute)
        facts = f"पहले तो {fact1}, वहीं {fact2}।"

    if endpoint:
        ends = [e1, e3]
        rng.shuffle(ends)  # mention order in the question randomized independent of the answer
        question = f"{ends[0]} और {ends[1]} में से कौन {comparator_word} है?"
        answer = e1  # true by construction: e1 > e2 > e3, regardless of question mention order
        task_type = "transitive_endpoint"
    else:
        ask_max = rng.random() < 0.5
        question = f"इन तीनों में सबसे {comparator_word if ask_max else 'कम ' + comparator_word} कौन है?"
        answer = e1 if ask_max else e3
        task_type = "transitive_superlative"

    return {"prompt": f"{facts} {question}", "answer": answer, "task_type": task_type,
            "attribute": attr_name, "structure": structure}


def generate_split(split: str, count: int, name_pools: dict, rng: random.Random, allow_novel_structure: bool) -> list:
    examples, seen_prompts = [], set()
    is_test = split in ("test_seen", "test_novel_structure")
    attempts, max_attempts = 0, count * 20  # bails out rather than looping forever if the space is exhausted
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

        if ex["prompt"] in seen_prompts:  # skip exact duplicates rather than let them pad the count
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

    manifest = {"language": "hindi", "seed": SEED, "splits": {}, "name_pools": name_pools,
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
