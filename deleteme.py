
import re
import pandas as pd
from collections import Counter, defaultdict
from tqdm import tqdm

# ==================================================
# 1. CONFIGURATION
# ==================================================

INPUT_FILE = "final_merged_50000.csv"
OUTPUT_FILE = "filtered_compound_ngrams.csv"

TEXT_COL = "job_description"
ID_COL = "job_posting_id"

NGRAM_SIZES = [3, 4, 5]

MIN_DOCUMENT_FREQUENCY = 3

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

# Generic words that often create non-skill phrases.
# Use carefully: these may also occur in genuine skills.
GENERIC_TERMS = {
    "team", "employee", "employer", "candidate",
    "applicant", "position", "job", "company",
    "organization", "opportunity", "experience",
    "years", "hours", "week", "day", "month",
    "salary", "benefits", "required", "preferred",
    "ability", "looking", "committed"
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

df = df.dropna(subset=[TEXT_COL, ID_COL])

df[TEXT_COL] = df[TEXT_COL].astype(str)

print("Total job descriptions:", len(df))

# ==================================================
# 5. NORMALIZATION
# ==================================================

def normalize_phrase(words):

    return " ".join(words).lower().strip()


# ==================================================
# 6. INITIALISE COUNTERS
# ==================================================

occurrence_frequency = Counter()
document_frequency = defaultdict(set)

# ==================================================
# 7. TOKENIZATION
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
# 8. N-GRAM EXTRACTION
# ==================================================

for row in tqdm(
    df.itertuples(index=False),
    total=len(df),
    desc="Extracting compound phrases"
):

    doc_id = getattr(row, ID_COL)
    text = getattr(row, TEXT_COL)

    phrases_in_doc = set()

    for words in tokenize_sentences(text):

        for n in NGRAM_SIZES:

            for i in range(len(words) - n + 1):

                phrase_words = words[i:i+n]

                # ----------------------------------
                # A. Reject any stopword in phrase
                # ----------------------------------

                if any(
                    word in STOPWORDS
                    for word in phrase_words
                ):
                    continue

                phrase = normalize_phrase(phrase_words)

                # ----------------------------------
                # B. Remove boilerplate phrases
                # ----------------------------------

                if phrase in BOILERPLATE_PHRASES:
                    continue

                # ----------------------------------
                # C. Remove generic expressions
                # ----------------------------------

                if any(
                    word in GENERIC_TERMS
                    for word in phrase_words
                ):
                    continue

                # ----------------------------------
                # D. Store valid phrases
                # ----------------------------------

                occurrence_frequency[phrase] += 1

                phrases_in_doc.add(phrase)

    # Count each phrase once per JD
    for phrase in phrases_in_doc:

        document_frequency[phrase].add(doc_id)


# ==================================================
# 9. CREATE RESULTS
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

# ==========================================
# FREQUENCY THRESHOLD FILTERING
# ==========================================

TOTAL_DOCS = df[ID_COL].nunique()

MIN_OCCURRENCE_PERCENT = 10
MIN_DOCUMENT_PERCENT = 20

MIN_OCCURRENCE_COUNT = (
    TOTAL_DOCS * MIN_OCCURRENCE_PERCENT / 100
)

MIN_DOCUMENT_COUNT = (
    TOTAL_DOCS * MIN_DOCUMENT_PERCENT / 100
)

print("Total unique JDs:", TOTAL_DOCS)
print("Minimum occurrence count:", MIN_OCCURRENCE_COUNT)
print("Minimum document count:", MIN_DOCUMENT_COUNT)

# ==========================================
# APPLY BOTH CONDITIONS
# ==========================================

results["occurrence_percent"] = (
    results["occurrence_frequency"] / TOTAL_DOCS * 100
)

results["document_percent"] = (
    results["document_frequency"] / TOTAL_DOCS * 100
)

results = results[
    (results["occurrence_frequency"] >= MIN_OCCURRENCE_COUNT) &
    (results["document_frequency"] >= MIN_DOCUMENT_COUNT)
]

# ==========================================
# RANK RESULTS
# ==========================================

results = results.sort_values(
    by=["document_frequency", "occurrence_frequency"],
    ascending=[False, False]
).reset_index(drop=True)

# ==========================================
# EXPORT
# ==========================================

results.to_csv(
    "filtered_compound_ngrams.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nFiltered candidate phrases:", len(results))
print(results.head(100).to_string(index=False))
