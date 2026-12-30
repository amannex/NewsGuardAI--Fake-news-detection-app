import re

from tensorflow.keras.preprocessing.sequence import pad_sequences

# Marks left by the publisher, not by the story. In the training data they give the
# answer away: nearly every real article says "Reuters" and many fake ones say
# "Featured image via". Removing them makes the model read the article itself.
GIVEAWAYS = [
    r"^.{0,80}?\(\s*reuters\s*\)\s*[-–—:]*",               # WASHINGTON (Reuters) -
    r"^[A-Z]{3,}[A-Za-z.,/ ]{0,40}\s[-–—]\s",              # WASHINGTON -
    r"https?\s*:?//\S+|www\.\S+|\S*pic\.twitter\.com\S*|\S+\.(?:com|org|net)\b\S*",
    r"@\w+|#\w+",
    r"\(?\bphoto (?:by|credit|via)\b[^.\n]{0,80}",
    r"\bfeatured? (?:image|photo)\b[^.\n]{0,80}",
    r"\b(?:image|images|photo|screen ?capture|screenshot|screengrab) (?:via|from|by|courtesy)\b[^.\n]{0,60}",
    r"\bgetty(?: images?)?\b|\bscreen ?capture\b|\bscreenshot\b|\bscreengrab\b",
    r"\bread more\s*:?|\bwatch\s*:|\bvia\s*:|\[?\bvideo\]",
    r"\b(?:thomson )?reuters\b|\b21st century wire\b|\b21wire\b|\bbreitbart\b",
]
_GIVEAWAYS = [
    # The city rule needs real capitals, so only that one is case sensitive.
    re.compile(p, 0 if p.startswith("^[A-Z]") else re.IGNORECASE)
    for p in GIVEAWAYS
]


def clean_text(text):
    text = str(text).strip()
    for pattern in _GIVEAWAYS:
        text = pattern.sub(" ", text).strip()
    text = text.lower()
    # Some sources lost their apostrophes ("don t"), which also gives them away.
    text = re.sub(r"['’`]", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\b(?:[b-hj-z]|ve|ll|re|didn|doesn|isn|wasn|don|couldn|wouldn|hasn|haven|aren|weren|shouldn)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def to_model_input(tokenizer, texts, max_length):
    """Turn raw text into the padded word numbers the model reads.

    Training, prediction and LIME all call this, so they cannot drift apart.
    """
    sequences = tokenizer.texts_to_sequences([clean_text(t) for t in texts])
    return pad_sequences(sequences, maxlen=max_length, padding="post", truncating="post")
