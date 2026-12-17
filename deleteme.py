
import re
import spacy
import pandas as pd

from collections import Counter, defaultdict
from tqdm import tqdm
from time import time

# ==========================================
# 1. CONFIGURATION
# ==========================================

INPUT_FILE = "final_merged_50000.csv"
OUTPUT_FILE = "filtered_compound_ngrams.csv"

TEXT_COL = "job_description"
ID_COL = "job_posting_id"

NGRAM_SIZES = [2, 3, 4, 5]

MIN_DOCUMENT_FREQUENCY = 2

# Start with 2. Test 4 if RAM permits.
N_PROCESSES = 2

BATCH_SIZE = 1000

ALLOWED_POS = {"NOUN", "PROPN", "ADJ"}
NOUN_POS = {"NOUN", "PROPN"}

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
# 2. MAIN PROCESSING FUNCTION
# ==========================================

def main():

    start_time = time()

    # Load input data
    print("Loading job descriptions...")

    df = pd.read_csv(INPUT_FILE)

    required_cols = [TEXT_COL, ID_COL]

    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    df = df.dropna(subset=required_cols).copy()

    df[TEXT_COL] = df[TEXT_COL].astype(str)
    df[ID_COL] = df[ID_COL].astype(str)

    print("Total JDs:", len(df))
    print("Unique JDs:", df[ID_COL].nunique())

    # ======================================
    # 3. LOAD OPTIMISED SPACY PIPELINE
    # ======================================

    print("Loading spaCy model...")

    nlp = spacy.load(
        "en_core_web_sm",
        disable=["parser", "ner", "lemmatizer"]
    )

    # Add sentence boundaries without dependency parsing
    nlp.add_pipe("sentencizer")

    print("Pipeline:", nlp.pipe_names)
    print("Processes:", N_PROCESSES)
    print("Batch size:", BATCH_SIZE)

    # ======================================
    # 4. INITIALISE COUNTERS
    # ======================================

    occurrence_frequency = Counter()
    document_frequency = defaultdict(set)

    # Pass job ID as context to each worker
    text_stream = (
        (text, doc_id)
        for text, doc_id in zip(df[TEXT_COL], df[ID_COL])
    )

    # ======================================
    # 5. PARALLEL NLP PROCESSING
    # ======================================

    print("\nStarting parallel extraction...")

    processed = 0

    docs = nlp.pipe(
        text_stream,
        as_tuples=True,
        n_process=N_PROCESSES,
        batch_size=BATCH_SIZE
    )

    for doc, doc_id in tqdm(
        docs,
        total=len(df),
        desc="Processing JDs"
    ):

        phrases_in_doc = set()

        for sent in doc.sents:

            tokens = list(sent)

            for n in NGRAM_SIZES:

                for i in range(len(tokens) - n + 1):

                    selected = tokens[i:i+n]

                    # Stopword, punctuation and token filtering
                    if any(
                        token.is_stop
                        or token.is_punct
                        or token.is_space
                        or not token.is_alpha
                        for token in selected
                    ):
                        continue

                    # POS filtering
                    if any(
                        token.pos_ not in ALLOWED_POS
                        for token in selected
                    ):
                        continue

                    # At least two nouns/proper nouns
                    noun_count = sum(
                        token.pos_ in NOUN_POS
                        for token in selected
                    )

                    if noun_count < 2:
                        continue

                    # Preserve original token forms
                    phrase = " ".join(
                        token.text.lower()
                        for token in selected
                    )

                    phrase = re.sub(
                        r"\s+", " ", phrase
                    ).strip()

                    # Boilerplate filtering
                    if phrase in BOILERPLATE:
                        continue

                    occurrence_frequency[phrase] += 1
                    phrases_in_doc.add(phrase)

        # Document frequency: once per JD
        for phrase in phrases_in_doc:
            document_frequency[phrase].add(doc_id)

        processed += 1

    # ======================================
    # 6. CREATE RESULTS
    # ======================================

    print("\nCreating results...")

    results = pd.DataFrame([
        {
            "skill_phrase": phrase,
            "word_count": len(phrase.split()),
            "occurrence_frequency": count,
            "document_frequency": len(document_frequency[phrase])
        }
        for phrase, count in occurrence_frequency.items()
    ])

    # ======================================
    # 7. FILTER RESULTS
    # ======================================

    results = results[
        results["document_frequency"] >= MIN_DOCUMENT_FREQUENCY
    ].copy()

    total_unique_jds = df[ID_COL].nunique()

    results["document_share_pct"] = (
        results["document_frequency"] / total_unique_jds
    ) * 100

    results = results.sort_values(
        ["document_frequency", "occurrence_frequency"],
        ascending=[False, False]
    ).reset_index(drop=True)

    # ======================================
    # 8. EXPORT
    # ======================================

    results.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # ======================================
    # 9. SUMMARY
    # ======================================

    elapsed = time() - start_time

    print("\n========== SUMMARY ==========")

    print("JDs processed:", processed)
    print("Unique JDs:", total_unique_jds)
    print("Unique phrases:", len(results))
    print("Elapsed time:", round(elapsed, 2), "seconds")

    print("\nN-gram distribution:")

    print(
        results.groupby("word_count").agg(
            unique_phrases=("skill_phrase", "count"),
            total_occurrences=("occurrence_frequency", "sum")
        )
    )

    print("\nTop 50 phrases:")
    print(results.head(50).to_string(index=False))

    print("\nExported:", OUTPUT_FILE)


# ==========================================
# 10. WINDOWS MULTIPROCESSING ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
