
import re
import spacy
import pandas as pd

from collections import Counter, defaultdict
from tqdm import tqdm

# ==========================================
# 1. CONFIGURATION
# ==========================================

INPUT_FILE = "final_merged_50000.csv"
OUTPUT_FILE = "filtered_compound_ngrams.csv"

TEXT_COL = "job_description"
ID_COL = "job_posting_id"

NGRAM_SIZES = [2, 3, 4, 5]

MIN_DOCUMENT_FREQUENCY = 2

ALLOWED_POS = {"NOUN", "PROPN", "ADJ"}

# Common job advertisement boilerplate
BOILERPLATE = {
    "equal opportunity employer",
    "join our team",
    "years of experience",
    "high school diploma",
    "paid time off",
    "ability to work",
    "we are looking",
    "we are committed",
    "work environment",
    "job description",
    "apply now",
    "learn more",
    "please note",
    "must be able",
    "reasonable accommodation"
}

# ==========================================
# 2. LOAD DATA
# ==========================================

print("Loading job descriptions...")

df = pd.read_csv(INPUT_FILE)

required_cols = [TEXT_COL, ID_COL]

for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

df = df.dropna(subset=required_cols).copy()

df[TEXT_COL] = df[TEXT_COL].astype(str)

print("Total JDs:", len(df))

# ==========================================
# 3. LOAD SPACY
# ==========================================

print("Loading spaCy model...")

nlp = spacy.load("en_core_web_sm")

# ==========================================
# 4. INITIALISE COUNTERS
# ==========================================

occurrence_frequency = Counter()
document_frequency = defaultdict(set)

# ==========================================
# 5. EXTRACT FILTERED N-GRAMS
# ==========================================

texts = df[TEXT_COL].tolist()
doc_ids = df[ID_COL].tolist()

print("Extracting filtered n-grams...")

for doc_id, doc in tqdm(
    zip(doc_ids, nlp.pipe(texts, batch_size=64)),
    total=len(texts),
    desc="Processing JDs"
):

    phrases_in_doc = set()

    for sent in doc.sents:

        tokens = list(sent)

        for n in NGRAM_SIZES:

            for i in range(len(tokens) - n + 1):

                selected = tokens[i:i+n]

                # 1. Strict contiguous phrase:
                # Reject stopwords, punctuation and non-alphabetic tokens
                if any(
                    token.is_stop
                    or token.is_punct
                    or token.is_space
                    or not token.is_alpha
                    for token in selected
                ):
                    continue

                # 2. POS filtering
                if any(token.pos_ not in ALLOWED_POS for token in selected):
                    continue

                # 3. Require at least two nouns/proper nouns
                noun_count = sum(
                    token.pos_ in {"NOUN", "PROPN"}
                    for token in selected
                )

                if noun_count < 2:
                    continue

                # Preserve original word forms, lowercase only
                phrase = " ".join(
                    token.text.lower() for token in selected
                )

                phrase = re.sub(r"\s+", " ", phrase).strip()

                # 4. Boilerplate removal
                if phrase in BOILERPLATE:
                    continue

                occurrence_frequency[phrase] += 1
                phrases_in_doc.add(phrase)

    # Document frequency: count once per JD
    for phrase in phrases_in_doc:
        document_frequency[phrase].add(doc_id)

# ==========================================
# 6. CREATE RESULTS
# ==========================================

results = pd.DataFrame([
    {
        "skill_phrase": phrase,
        "word_count": len(phrase.split()),
        "occurrence_frequency": count,
        "document_frequency": len(document_frequency[phrase])
    }
    for phrase, count in occurrence_frequency.items()
])

# ==========================================
# 7. FILTER AND CALCULATE SHARE
# ==========================================

results = results[
    results["document_frequency"] >= MIN_DOCUMENT_FREQUENCY
].copy()

total_unique_jds = df[ID_COL].nunique()

results["document_share_pct"] = (
    results["document_frequency"] / total_unique_jds
) * 100

# ==========================================
# 8. SORT AND EXPORT
# ==========================================

results = results.sort_values(
    ["document_frequency", "occurrence_frequency"],
    ascending=[False, False]
).reset_index(drop=True)

results.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 9. SUMMARY
# ==========================================

print("\n========== EXTRACTION SUMMARY ==========")

print("Total JDs processed:", len(df))
print("Unique JDs:", total_unique_jds)
print("Unique phrases after filtering:", len(results))

print("\nN-gram distribution:")

print(
    results.groupby("word_count").agg(
        unique_phrases=("skill_phrase", "count"),
        total_occurrences=("occurrence_frequency", "sum")
    )
)

print("\nTop 50 candidate phrases:")

print(results.head(50).to_string(index=False))

print("\nExported:", OUTPUT_FILE)
