import sys
import pytest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detect.extract import extract, find_emails, find_phones, find_upi_ids, find_urls, normalize


# ---------- Step 3: phones (clean text) ----------
@pytest.mark.parametrize("text, expected", [
    ("call me on 5123456789 when you reach the gate", ["5123456789"]),
    ("my number is +91 9876543210", ["9876543210"]),
    ("whatsapp +91-98765-43210 pls", ["9876543210"]),
    ("UPI pe 56225 14610 pe PhonePe kar dena", ["5622514610"]),
    ("call 5123456789 or text 5123456789", ["5123456789"]),             # same number once
    ("call 5123456789, or my wife on 9988776655.", ["5123456789", "9988776655"]),
])
def test_phone_found(text, expected):
    assert find_phones(text) == expected


@pytest.mark.parametrize("text", [
    "Please transfer Rs 18,900 to the houseboat account",               # money
    "rate 1500 for 30% off, check-in 11am on 12/05/2026",               # price, percent, time, date
    "booking ref 15123456789 confirmed",                                # 11 digits, not a phone
    "pin code 560001, flat 402",                                        # short numbers
])
def test_phone_not_found(text):
    assert find_phones(text) == []


# ---------- Step 4: UPI IDs vs emails ----------
@pytest.mark.parametrize("text, upi, emails", [
    ("pay on ritu.stay@fakeupi", ["ritu.stay@fakeupi"], []),
    ("send to ooty.inv@okaxis.", ["ooty.inv@okaxis"], []),                # trailing full stop
    ("GPay 9876543210@ybl now", ["9876543210@ybl"], []),
    ("mail me at host.ritu@gmail.com", [], ["host.ritu@gmail.com"]),
    ("Host.Ritu@Gmail.COM is my email", [], ["host.ritu@gmail.com"]),   # lowercased
    ("UPI ritu@okaxis or email ritu@yahoo.co.in", ["ritu@okaxis"], ["ritu@yahoo.co.in"]),
])
def test_upi_vs_email(text, upi, emails):
    assert find_upi_ids(text) == upi
    assert find_emails(text) == emails


# ---------- Step 5: URLs ----------
@pytest.mark.parametrize("text, expected", [
    ("verify here: https://airbnb-verify.example/gate42", ["airbnb-verify.example/gate42"]),
    ("here's the entrance pin: maps.example/gate42.", ["maps.example/gate42"]),
    ("KYC karo kolkata-kyc.com/hf4 pe Aadhaar daal do", ["kolkata-kyc.com/hf4"]),
    ("see www.stays.in for photos", ["www.stays.in"]),
    ("HTTP://Bit.ly/AbC9", ["bit.ly/abc9"]),
])
def test_url_found(text, expected):
    assert find_urls(text) == expected


@pytest.mark.parametrize("text", [
    "pay on ritu.stay@fakeupi",          # UPI, not a URL
    "mail host.ritu@gmail.com",          # email, not a URL
    "metro is 1.5 km away",              # decimal
    "Wifi/heater ke liye 600",           # slash but no domain
    "e.g. bring towels",                 # abbreviation
])
def test_url_not_found(text):
    assert find_urls(text) == []


# ---------- Step 6: normalisation (undo disguises), checked through extract() ----------
@pytest.mark.parametrize("text, phones", [
    ("message me on WhatsApp 5 1 9 0 3 6 2 8 2 7, I answer quicker", ["5190362827"]),
    ("email at + 9 1 - 5 6 9 7 0 - 2 9 5 2 1 contact", ["5697029521"]),
    ("call on nine one five nine zero nine nine two four four six three in May", ["5909924463"]),
    ("mera number paanch ek do teen chaar paanch chhe saat aath nau hai", ["5123456789"]),  # Hindi number words
])
def test_normalize_phones(text, phones):
    assert extract(text)["phones"] == phones


def test_normalize_dotted_keywords():
    assert "UPI" in normalize("pay on my U.P.I outside the app")
    assert "Telegram" in normalize("apna T.e.l.e.g.r.a.m bhejo")


@pytest.mark.parametrize("text", [
    "pay on ritu.stay@fakeupi",
    "pin: maps.example/gate42",
    "metro is 1.5 km away",
])
def test_normalize_keeps_real_evidence(text):
    assert normalize(text) == text


@pytest.mark.parametrize("text, key, expected", [
    ("send to ritu.stay (at) okaxis", "upi_ids", ["ritu.stay@okaxis"]),
    ("send to ritu.stay at the rate okaxis", "upi_ids", ["ritu.stay@okaxis"]),
    ("open airbnb-verify [dot] example/x", "urls", ["airbnb-verify.example/x"]),
])
def test_normalize_spelled_symbols(text, key, expected):
    assert extract(text)[key] == expected


def test_extract_shape():
    out = extract("hello there")
    assert out == {"phones": [], "upi_ids": [], "emails": [], "urls": []}



# ---------- Step 8: fixes after the held-out check (written from these RULES, not copied test messages) ----------
@pytest.mark.parametrize("text, key, expected", [
    ("UPI karo, ananya dot k at the rate okaxis pe", "upi_ids", ["ananya.k@okaxis"]),           # bare "dot" + "at the rate"
    ("mail me: priya dot s dot host at the rate gmail dot com", "emails", ["priya.s.host@gmail.com"]),
    ("verify at airbnb-help dot com/login now", "urls", ["airbnb-help.com/login"]),
    ("pay a at the rate ybl", "upi_ids", ["a@ybl"]),                                            # 1-letter name is allowed
])
def test_spelled_out_addresses(text, key, expected):
    assert extract(text)[key] == expected


@pytest.mark.parametrize("text", [
    "aap wh@ts@pp pe ho?",                 # leet keyword with two @ -> not an address
    "use G00gl3 P@y for this",             # leet keyword -> not an address
    "the dot on the map is the gate",      # normal sentence with the word "dot"
    "cleaning is charged at the rate of 500 per day",   # normal English "at the rate of"
])
def test_no_false_addresses(text):
    out = extract(text)
    assert out["upi_ids"] == [] and out["emails"] == [] and out["urls"] == []