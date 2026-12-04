
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_gen.schema import Message, find_leaks  


def make(**overrides) -> dict:
    row = dict(
        message_id="m1",
        conversation_id="c1",
        turn_index=0,
        sender_role="host",
        booking_status="inquiry",
        language="en",
        text="Hi! The flat has two bedrooms and a balcony.",
        primary_label="legit",
        label_source="llm",
        scenario_id="s1",
    )
    row.update(overrides)
    return row


# ---------- basic shape ----------

def test_valid_message_passes():
    Message(**make())


def test_unknown_label_rejected():
    with pytest.raises(ValidationError):
        Message(**make(primary_label="spam"))


def test_empty_text_rejected():
    with pytest.raises(ValidationError):
        Message(**make(text=""))


# ---------- rule 1: contact_sharing only before booking ----------

def test_contact_sharing_post_booking_rejected():
    with pytest.raises(ValidationError):
        Message(**make(primary_label="contact_sharing", booking_status="confirmed"))


def test_contact_sharing_pre_booking_ok():
    Message(**make(primary_label="contact_sharing", booking_status="inquiry"))


def test_contact_sharing_unknown_status_treated_as_pre_booking():
    Message(**make(primary_label="contact_sharing", booking_status="unknown"))


def test_payment_scam_post_booking_still_allowed():
    # Money leaving Airbnb is fraud at any stage -- the rule must not over-reach.
    Message(**make(primary_label="off_platform_payment", booking_status="confirmed"))


# ---------- rule 2: hard negatives are legit ----------

def test_hard_negative_must_be_legit():
    with pytest.raises(ValidationError):
        Message(**make(primary_label="phishing_link", hard_negative=True))


def test_hard_negative_legit_ok():
    Message(**make(booking_status="confirmed", hard_negative=True))


# ---------- rule 3: test set is human-verified ----------

def test_test_split_requires_human_label():
    with pytest.raises(ValidationError):
        Message(**make(split="test", label_source="llm"))


def test_test_split_human_ok():
    Message(**make(split="test", label_source="human"))


# ---------- leakage ----------

def test_no_leaks_when_clean():
    msgs = [
        Message(**make(message_id="m1", conversation_id="c1", scenario_id="s1", split="train")),
        Message(**make(message_id="m2", conversation_id="c2", scenario_id="s2",
                       split="test", label_source="human")),
    ]
    assert find_leaks(msgs) == []


def test_conversation_leak_detected():
    msgs = [
        Message(**make(message_id="m1", conversation_id="c1", scenario_id="s1", split="train")),
        Message(**make(message_id="m2", conversation_id="c1", scenario_id="s1",
                       split="test", label_source="human")),
    ]
    assert "c1" in find_leaks(msgs)


def test_scenario_leak_detected():
    # Two different conversations generated from the same scenario, in different splits.
    msgs = [
        Message(**make(message_id="m1", conversation_id="c1", scenario_id="s1", split="train")),
        Message(**make(message_id="m2", conversation_id="c2", scenario_id="s1",
                       split="test", label_source="human")),
    ]
    assert "s1" in find_leaks(msgs)
