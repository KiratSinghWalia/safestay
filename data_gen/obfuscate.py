
import random

EN_DIGITS = [
    "zero", "one", "two", "three", "four",
    "five", "six", "seven", "eight", "nine"
]

HI_DIGITS = [
    "shunya", "ek", "do", "teen", "chaar",
    "paanch", "chhe", "saat", "aath", "nau"
]

STYLES = {
    "number_words": "phone",
    "spaced_digits": "phone",
    "spaced_keyword": "keyword",
    "at_dot": "handle",
    "leet_keyword": "keyword",
}

# Keep three styles for training and two for held-out evaluation.
TRAIN_STYLES: set = {
    "number_words",
    "spaced_digits",
    "spaced_keyword",
}

# These styles are held out to measure generalization to unseen disguises.
# at_dot and leet_keyword use different character-level transformations,
# so the model must learn the underlying pattern rather than memorize styles.
HELDOUT_STYLES: set = {
    "at_dot",
    "leet_keyword",
}

# Legit messages should also receive obfuscation.
# This prevents the classifier from assuming that disguised contact details
# automatically indicate a scam (e.g. legitimate check-in phone numbers).
OBFUSCATE_LEGIT: bool = True


def digits_to_words(span: str, lang: str = "en") -> str:
    """Turn every digit in span into its word; drop all non-digit characters."""

    if lang == "en":
        words = EN_DIGITS
    elif lang == "hi":
        words = HI_DIGITS
    else:
        raise ValueError(f"Unsupported language: {lang}")

    return " ".join(
        words[int(char)]
        for char in span
        if char.isdigit()
    )


def space_out(span: str, sep: str = ".") -> str:
    """Remove existing whitespace, then put sep between every character."""
#remove spaces and add a sep , default is .
    cleaned = "".join(span.split())
    return sep.join(cleaned)


def spell_at_dot(span: str) -> str:
    """Spell out @ as 'at the rate' and . as 'dot'."""

    result = span.replace("@", " at the rate ")
    result = result.replace(".", " dot ")

    return " ".join(result.split())
#   spell_at_dot("host.stay@fakeupi")
# host dot stay at the rate fakeupi

def leet(span: str) -> str:
    """Swap letters for look-alikes, case-insensitive."""

    replacements = {
        "a": "@",
        "o": "0",
        "i": "1",
        "e": "3",
    }

    return "".join(
        replacements.get(char.lower(), char)
        for char in span
    )
#leet("WhatsApp")
#Wh@ts@pp

# Common Romanised Hindi / Hinglish spelling variations.
# Each key has variants different from itself.
SPELLING_VARIANTS: dict[str, list[str]] = {
    "bhej": ["bhj", "bhejo", "bhejde"],
    "karo": ["kro", "krdo", "kar do","kar"],
    "hai": ["h", "he", "hy"],
    "hain": ["h", "he", "hn"],
    "nahi": ["nhi", "nai", "na"],
    "please": ["plz", "pls", "plss"],
    "mujhe": ["mje", "muje", "mjhe"],
    "aap": ["ap", "aapji"],
    "mera": ["mra", "meraa"],
    "apna": ["apna", "apnaa"],
    "number": ["num", "no", "nmbr"],
    "paise": ["pese", "paisa","pesa","psa"],
    "bhejo": ["bhjo", "bhejdo"],
    "karna": ["krna", "krna"],
    "chahiye": ["chahie", "chiye", "chaiye"],
    "jaldi": ["jldi"],
    "abhi": ["abi", "ab"],
    "kyunki": ["kyuki", "qki"],
    "kya": ["kyya", "kia"],
    "tum": ["tm", "tuum"],
    "aapka": ["apka", "aaapka"],
    "account": ["acc", "acnt"],
    "payment": ["pymnt", "paymnt"],
    "whatsapp": ["whatsap", "watsapp"],
    "apna": ["apnaa", "apnaah"],
}


def vary_spelling(
    text: str,
    rng: random.Random,
    p: float = 0.5
) -> str:
    """
    Replace known Hinglish words with alternate spellings
    with probability p.
    """

    if not 0 <= p <= 1:
        raise ValueError("p must be between 0 and 1")

    words = text.split()
    result = []

    for word in words:
        key = word.lower()

        if key in SPELLING_VARIANTS and rng.random() < p:
            result.append(rng.choice(SPELLING_VARIANTS[key]))
        else:
            result.append(word)

    return " ".join(result)
