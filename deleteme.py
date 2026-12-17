BOILERPLATE = {
    "equal opportunity employer",
    "ability to work",
    "we are looking",
    "we are committed",
    "join our team",
    "years of experience",
    "hours per week",
    "without regard to race",
    "sexual orientation gender identity",
    "high school diploma",
    "race color religion",
    "regard to race",
    "dental and vision",
}

# These phrases are useful exclusion patterns,
# but should be reviewed before expanding.
EXCLUSION_PATTERNS = [
    "equal opportunity",
    "sexual orientation",
    "gender identity",
    "without regard to",
    "high school diploma",
    "years of experience",
    "hours per week",
    "join our team",
    "we are looking",
    "we are committed",
    "paid time off",
]


def normalize_phrase(text):
    text = text.lower().strip()
    text = re.sub(r"[^a-z\s-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text
