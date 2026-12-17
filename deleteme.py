
import re
import spacy
import pandas as pd

from collections import Counter, defaultdict
from tqdm import tqdm

# Load spaCy
nlp = spacy.load("en_core_web_sm")

# Existing DataFrame: df
# Columns: job_posting_id, job_description, job_posted_date

NGRAM_SIZES = [3, 4, 5]

occurrence_frequency = Counter()
document_frequency = defaultdict(set)

# Obvious job-advertisement noise
EXCLUDED_PHRASES = {
    "equal opportunity employer",
    "ability to work",
    "we are looking",
    "we are committed",
    "join our team",
    "years of experience",
    "high school diploma",
    "paid time off",
    "sexual orientation gender",
    "orientation gender identity"
}

# POS patterns to retain
ALLOWED_POS = {"NOUN", "PROPN", "ADJ"}

texts = df["job_description"].fillna("").astype(str).tolist()
doc_ids = df["job_posting_id"].tolist()

for doc_id, doc in tqdm(
    zip(
        doc_ids,
        nlp.pipe(texts, batch_size=64)
    ),
    total=len(texts),
    desc="Extracting N-grams"
):

    phrases_in_doc = set()

    # Process sentence by sentence
    for sent in doc.sents:

        tokens = [
            token for token in sent
            if token.pos_ in ALLOWED_POS
            and not token.is_punct
            and not token.is_space
            and not token.is_stop
            and token.is_alpha
        ]

        # Only consider actual contiguous sequences.
        for n in NGRAM_SIZES:

            for i in range(len(tokens) - n + 1):

                selected = tokens[i:i+n]

                # Ensure original tokens are contiguous.
                if any(
                    selected[j].i != selected[j-1].i + 1
                    for j in range(1, n)
                ):
                    continue

                # Require at least two nouns
                noun_count = sum(
                    t.pos_ in {"NOUN", "PROPN"}
                    for t in selected
                )

                if noun_count < 2:
                    continue

                phrase = " ".join(
                    t.lemma_.lower()
                    for t in selected
                )

                phrase = re.sub(r"\s+", " ", phrase).strip()

                if phrase in EXCLUDED_PHRASES:
                    continue

                phrases_in_doc.add(phrase)
                occurrence_frequency[phrase] += 1

    # Count each phrase only once per JD
    for phrase in phrases_in_doc:
        document_frequency[phrase].add(doc_id)


print("Extraction completed!")
print("Unique phrases:", len(occurrence_frequency))


#############################################################

results = pd.DataFrame([
    {
        "skill_phrase": phrase,
        "word_count": len(phrase.split()),
        "occurrence_frequency": count,
        "document_frequency": len(document_frequency[phrase])
    }
    for phrase, count in occurrence_frequency.items()
])

results = results.sort_values(
    ["document_frequency", "occurrence_frequency"],
    ascending=False
).reset_index(drop=True)

results.head(50)
