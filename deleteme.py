
import re
import pandas as pd
from collections import Counter, defaultdict
from tqdm import tqdm

# ==================================================
# 1. CONFIGURATION
# ==================================================

INPUT_FILE = "final_merged_50000.csv"
OUTPUT_FILE = "compound_skill_candidates.csv"

TEXT_COL = "job_description"
ID_COL = "job_posting_id"

NGRAM_SIZES = [3, 4, 5]

MAX_DOCUMENT_PERCENT = 5

# ==================================================
# 2. STOPWORDS
# ==================================================

STOPWORDS = {
    "a", "an", "the", "and", "or", "but",
    "in", "on", "at", "to", "of", "for",
    "with", "by", "from", "as", "is", "are",
    "be", "been", "being", "this", "that",
    "these", "those", "it", "its", "their",
    "they", "them", "we", "our", "you",
    "your", "who", "which", "what", "when",
    "where", "while", "if", "then", "than",
    "into", "through", "during", "within",
    "without", "about", "under", "over",
    "between", "after", "before", "up",
    "down", "all", "any", "each", "both",
    "such", "other", "some", "more", "most"
}

# ==================================================
# 3. BOILERPLATE PHRASES
# ==================================================

BOILERPLATE_PHRASES = {
    "equal opportunity employer",
    "ability to work",
    "we are looking",
    "we are committed",
    "join our team",
    "years of experience",
    "high school diploma",
    "paid time off",
    "without regard to race",
    "regard to race",
    "sexual orientation gender",
    "sexual orientation gender identity",
    "race color religion",
    "hours per week",
    "dental and vision",
    "work environment",
    "full time position",
    "part time position",
    "must be able",
    "ability to communicate",
    "valid driver license",
    "equal employment opportunity"
}

# ==================================================
# 4. LOAD DATA
# ==================================================

df = pd.read_csv(
    INPUT_FILE,
    usecols=[ID_COL, TEXT_COL],
    dtype={ID_COL: str},
    encoding="utf-8-sig"
)

df = df.dropna(subset=[ID_COL, TEXT_COL])

df[TEXT_COL] = df[TEXT_COL].astype(str)

TOTAL_DOCS = df[ID_COL].nunique()

MAX_DOCUMENT_COUNT = (
    TOTAL_DOCS * MAX_DOCUMENT_PERCENT / 100
)

print("Total JDs:", TOTAL_DOCS)
print("Maximum allowed document frequency:",
      MAX_DOCUMENT_COUNT)

# ==================================================
# 5. INITIALISE COUNTERS
# ==================================================

occurrence_frequency = Counter()
document_frequency = defaultdict(set)

# ==================================================
# 6. TOKENIZATION
# ==================================================

def tokenize_sentences(text):

    sentences = re.split(
        r'(?<=[.!?])\s+|\n+',
        text.lower()
    )

    for sentence in sentences:

        words = re.findall(
            r"[a-z]+(?:['-][a-z]+)*",
            sentence
        )

        if words:
            yield words

# ==================================================
# 7. N-GRAM EXTRACTION
# ==================================================

for row in tqdm(
    df.itertuples(index=False),
    total=len(df),
    desc="Extracting N-grams"
):

    doc_id = getattr(row, ID_COL)
    text = getattr(row, TEXT_COL)

    phrases_in_doc = set()

    for words in tokenize_sentences(text):

        for n in NGRAM_SIZES:

            for i in range(len(words) - n + 1):

                phrase_words = words[i:i+n]

                # Reject the entire N-gram if
                # ANY stopword is present.
                if any(word in STOPWORDS
                       for word in phrase_words):
                    continue

                phrase = " ".join(phrase_words)

                # Remove boilerplate phrases
                if any(
                    boilerplate in phrase
                    for boilerplate in BOILERPLATE_PHRASES
                ):
                    continue

                # Count every occurrence
                occurrence_frequency[phrase] += 1

                # Count once per document
                phrases_in_doc.add(phrase)

    for phrase in phrases_in_doc:
        document_frequency[phrase].add(doc_id)

# ==================================================
# 8. CREATE RESULTS
# ==================================================

results = pd.DataFrame([

    {
        "skill_phrase": phrase,
        "word_count": len(phrase.split()),
        "occurrence_frequency": count,
        "document_frequency": len(document_frequency[phrase])
    }

    for phrase, count in occurrence_frequency.items()

])

print("\nUnique raw phrases:", len(results))

# ==================================================
# 9. CALCULATE DOCUMENT FREQUENCY %
# ==================================================

results["document_percent"] = (
    results["document_frequency"] / TOTAL_DOCS * 100
)

# ==================================================
# 10. REMOVE COMMON PHRASES
# ==================================================

# Retain phrases appearing in LESS THAN 5%
# of all distinct job descriptions.

results = results[
    results["document_percent"] < MAX_DOCUMENT_PERCENT
].copy()

# ==================================================
# 11. RANK RESULTS
# ==================================================

results = results.sort_values(
    by=[
        "document_frequency",
        "occurrence_frequency"
    ],
    ascending=[False, False]
).reset_index(drop=True)

# ==================================================
# 12. EXPORT
# ==================================================

results.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\nExtraction completed!")

print("Remaining candidate phrases:", len(results))

print("\nTop 100 candidate phrases:")

print(results.head(100).to_string(index=False))

print("\nSaved to:", OUTPUT_FILE)
