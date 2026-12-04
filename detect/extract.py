
import re

# ---------------------------------------------------------------- helpers

def _unique(items: list[str]) -> list[str]:
    """Remove duplicates, keep the order of first appearance."""
    return list(dict.fromkeys(items))


# Number words -> digits. English + common Hindi/Hinglish spellings.
NUMBER_WORDS = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "shunya": "0", "ek": "1", "do": "2", "teen": "3", "chaar": "4", "char": "4",
    "paanch": "5", "panch": "5", "chhe": "6", "che": "6", "saat": "7", "aath": "8", "nau": "9",
}
# Longest words first, so "chaar" is tried before "char".
_NUM_WORD = "(?:" + "|".join(sorted(NUMBER_WORDS, key=len, reverse=True)) + ")"

# ---------------------------------------------------------------- Step 6: normalise

# 7+ number words in a row ("nine one five ..."). One or two alone ("bhej do") are left alone.
_NUM_WORD_RUN = re.compile(rf"\b{_NUM_WORD}(?:[\s-]+{_NUM_WORD}){{6,}}\b", re.IGNORECASE)
# 7+ digits with spaces/dashes between them ("5 1 9 0 ...", "+ 9 1 - 5 6 9 7 0 - ...").
_SPACED_DIGITS = re.compile(r"(?:\+\s*)?\d(?:\s*[-\s]\s*\d){6,}")
# Single letters joined by dots: "U.P.I", "T.e.l.e.g.r.a.m" (not followed by more domain/email text).
_DOTTED_WORD = re.compile(r"\b(?:[A-Za-z]\.){2,}[A-Za-z]\b(?!\.?[A-Za-z0-9@/])")
# Spelled-out symbols. "at the rate of" (normal English) is NOT an @.
_SPELLED_AT = re.compile(r"\s*(?:\(at\)|\[at\]|\bat the rate\b(?!\s+of\b))\s*", re.IGNORECASE)
_SPELLED_DOT = re.compile(r"\s*(?:\(dot\)|\[dot\])\s*", re.IGNORECASE)
# A whole spelled-out address: "rohit dot udr at the rate example dot com", "shimla dot h at the rate fakeupi".
# Only inside this shape is a bare word "dot" turned into "." -- so normal sentences are never touched.
_WORD = r"[A-Za-z0-9][\w-]*"
_SPELLED_ADDRESS = re.compile(
    rf"\b{_WORD}(?:\s+dot\s+{_WORD})*\s*(?:@|\bat the rate\b(?!\s+of\b)|\(at\)|\[at\])\s*{_WORD}(?:\s+dot\s+{_WORD})*",
    re.IGNORECASE,
)
# A spelled-out link ending: "airbnb-verify dot com/x" (only before a known domain ending).
_SPELLED_DOMAIN = re.compile(r"\b([\w-]+)\s+dot\s+(com|in|co|net|org|xyz|io|ly|me|info|example)\b", re.IGNORECASE)


def _words_to_digits(match: re.Match) -> str:
    words = re.findall(_NUM_WORD, match.group(0), flags=re.IGNORECASE)
    return "".join(NUMBER_WORDS[w.lower()] for w in words)


def _join_spaced_digits(match: re.Match) -> str:
    chunk = match.group(0)
    # Only join if it really looks spaced out (3+ "digit space digit" gaps), so "98765 43210" stays as is.
    if len(re.findall(r"\d\s\d", chunk)) < 3:
        return chunk
    return re.sub(r"[^\d+]", "", chunk)


def _join_spelled_address(match: re.Match) -> str:
    chunk = re.sub(r"\s*(?:\bat the rate\b(?!\s+of\b)|\(at\)|\[at\])\s*", "@", match.group(0), flags=re.IGNORECASE)
    chunk = re.sub(r"\s+dot\s+", ".", chunk, flags=re.IGNORECASE)
    return re.sub(r"\s*@\s*", "@", chunk)


def normalize(text: str) -> str:
    """Step 6: undo disguises (spelled addresses, spelled symbols, dotted keywords, number words, spaced digits)."""
    text = _SPELLED_ADDRESS.sub(_join_spelled_address, text)
    text = _SPELLED_DOMAIN.sub(lambda m: f"{m.group(1)}.{m.group(2)}", text)
    text = _SPELLED_AT.sub("@", text)
    text = _SPELLED_DOT.sub(".", text)
    text = _DOTTED_WORD.sub(lambda m: m.group(0).replace(".", ""), text)
    text = _NUM_WORD_RUN.sub(_words_to_digits, text)
    text = _SPACED_DIGITS.sub(_join_spaced_digits, text)
    return text

# ---------------------------------------------------------------- Step 3: phones

# optional +91 / 91 / 0 prefix, then 10 digits with at most one space or dash between digits.
# (?<![\w@]) and (?![\w@]) = not glued to other letters/digits/@ (so not inside a longer number or a UPI ID).
_PHONE = re.compile(r"(?<![\w@])(?:\+?91[\s-]?|0)?(\d(?:[\s-]?\d){9})(?![\w@])")


def find_phones(text: str) -> list[str]:
    """Step 3: 10-digit mobile numbers, canonical = 10 digits only (no +91, spaces or dashes)."""
    phones = []
    for match in _PHONE.finditer(text):
        digits = re.sub(r"\D", "", match.group(1))
        if digits[0] in "56789":  # real Indian mobiles start 6-9; our synthetic data uses 5
            phones.append(digits)
    return _unique(phones)

# ---------------------------------------------------------------- Step 4: UPI IDs vs emails

# name@something. The part after @ decides: no dot -> UPI handle, has a dot -> email domain.
# Not glued to another @ on either side, so "wh@ts@pp" is not an address.
_AT_ADDRESS = re.compile(
    r"(?<![\w.@])([\w.\-]{1,})@([A-Za-z][A-Za-z0-9\-]*(?:\.[A-Za-z][A-Za-z0-9\-]*)*)(?![\w@])"
)


def _addresses(text: str):
    for match in _AT_ADDRESS.finditer(text):
        name = match.group(1).rstrip(".").lower()
        domain = match.group(2).rstrip(".").lower()
        yield name, domain


def find_upi_ids(text: str) -> list[str]:
    """Step 4: name@handle where the handle has NO dot (okaxis, ybl, fakeupi). Lowercase."""
    return _unique([f"{n}@{d}" for n, d in _addresses(text) if "." not in d and len(d) >= 2])


def find_emails(text: str) -> list[str]:
    """Step 4: name@domain where the domain HAS a dot (gmail.com, yahoo.co.in). Lowercase."""
    return _unique([f"{n}@{d}" for n, d in _addresses(text) if "." in d])

# ---------------------------------------------------------------- Step 5: URLs

# optional http(s)://, then host with at least one dot and a 2+ letter ending, then optional /path.
# (?<![\w@.\-]) stops it starting in the middle of an email/UPI name; (?![\w@]) stops "ritu.stay" in "ritu.stay@...".
_URL = re.compile(
    r"(?<![\w@.\-])(?:https?://)?((?:www\.)?[a-z0-9][a-z0-9\-]*(?:\.[a-z0-9\-]+)*\.[a-z]{2,}(?:/[^\s,]*)?)(?![\w@])",
    re.IGNORECASE,
)
_ABBREVIATION = re.compile(r"(?:[a-z]\.)+[a-z]?")  # "e.g", "i.e"


def find_urls(text: str) -> list[str]:
    """Step 5: links, canonical = lowercase, no http(s)://, no trailing punctuation."""
    urls = []
    for match in _URL.finditer(text):
        url = match.group(1).lower().rstrip(".,)")
        host = url.split("/")[0]
        if _ABBREVIATION.fullmatch(host):
            continue
        urls.append(url)
    return _unique(urls)

# ---------------------------------------------------------------- all together

def extract(text: str) -> dict[str, list[str]]:
    """Normalise once, then run every finder on the normalised text."""
    clean = normalize(text)
    return {
        "phones": find_phones(clean),
        "upi_ids": find_upi_ids(clean),
        "emails": find_emails(clean),
        "urls": find_urls(clean),
    }