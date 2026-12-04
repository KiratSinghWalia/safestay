
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_gen.obfuscate as ob  # noqa: E402


# ---------- transforms ----------

def test_digits_to_words_en():
    assert ob.digits_to_words("98765 43210", "en") == \
        "nine eight seven six five four three two one zero"


def test_digits_to_words_hi():
    assert ob.digits_to_words("98", "hi") == "nau aath"


def test_digits_to_words_drops_symbols():
    assert ob.digits_to_words("+91-70", "en") == "nine one seven zero"


def test_space_out_default():
    assert ob.space_out("whatsapp") == "w.h.a.t.s.a.p.p"


def test_space_out_digits():
    assert ob.space_out("98 76", " ") == "9 8 7 6"


def test_spell_at_dot():
    assert ob.spell_at_dot("host.stay@fakeupi") == "host dot stay at the rate fakeupi"


def test_leet_keeps_case_of_untouched_letters():
    assert ob.leet("WhatsApp") == "Wh@ts@pp"


def test_leet_all_rules():
    assert ob.leet("telegram video") == "t3l3gr@m v1d30"


# ---------- spelling variants ----------

def test_spelling_dict_size_and_shape():
    v = ob.SPELLING_VARIANTS
    assert len(v) >= 15
    for key, variants in v.items():
        assert key == key.lower() and " " not in key
        assert variants, f"{key} has no variants"
        assert key not in variants, f"{key} lists itself"


def test_vary_spelling_p0_unchanged():
    text = "aap " + " ".join(list(ob.SPELLING_VARIANTS)[:3])
    assert ob.vary_spelling(text, random.Random(0), p=0.0) == text


def test_vary_spelling_p1_changes_every_known_word():
    keys = list(ob.SPELLING_VARIANTS)[:5]
    out = ob.vary_spelling("hello " + " ".join(keys), random.Random(0), p=1.0).split(" ")
    assert out[0] == "hello"
    for key, word in zip(keys, out[1:]):
        assert word in ob.SPELLING_VARIANTS[key]


# ---------- style split ----------

def test_style_split_is_complete_and_disjoint():
    assert ob.TRAIN_STYLES and ob.HELDOUT_STYLES
    assert not (ob.TRAIN_STYLES & ob.HELDOUT_STYLES)
    assert ob.TRAIN_STYLES | ob.HELDOUT_STYLES == set(ob.STYLES)
