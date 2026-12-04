"""SafeStay data schema.

One row = one message. Conversation-level fields (booking_status, scenario_id)
are repeated on every message of that conversation.
Label rules come from docs/taxonomy.md -- keep the two in sync.
"""
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, model_validator


class SenderRole(str, Enum):
    GUEST = "guest"
    HOST = "host"
#who actually sends the message. 

class BookingStatus(str, Enum):
    INQUIRY = "inquiry" #this is pre booking 
    CONFIRMED = "confirmed" # post 
    UNKNOWN = "unknown" #pre 
    CANCELLED = "cancelled"  # pre-booking: no active stay, so no legit reason to move contact off-platform

PRE_BOOKING = {
    BookingStatus.INQUIRY,
    BookingStatus.UNKNOWN,
    BookingStatus.CANCELLED,
}
POST_BOOKING = {
    BookingStatus.CONFIRMED,
}
#basically booking status tags we need for each booking. 

class Language(str, Enum):
    EN = "en"
    HI = "hi"
    HINGLISH = "hinglish"


class PrimaryLabel(str, Enum):
    PHISHING_LINK = "phishing_link" #basically when we give links or something to submit info and all for payment or add info that may look like platform
    OFF_PLATFORM_PAYMENT = "off_platform_payment" #giving UPI id or something
    CONTACT_SHARING = "contact_sharing" # phone number etc.
    LEGIT = "legit"


class LabelSource(str, Enum):
    LLM = "llm"        # label given by the generator prompt
    RULE = "rule"      # label given by a regex/heuristic
    HUMAN = "human"    # label checked by a person


class Split(str, Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"


class Message(BaseModel):
    # --- identity ---
    message_id: str
    conversation_id: str
    turn_index: int = Field(ge=0)

    # --- context (the model needs these, not just the text) ---
    sender_role: SenderRole
    booking_status: BookingStatus
    language: Language

    # --- content ---
    text: str = Field(min_length=1)

    # --- labels (see taxonomy.md) ---
    primary_label: PrimaryLabel
    urgency_pressure: bool = False
    hard_negative: bool = False
    obfuscated: bool = False

    # --- bookkeeping ---
    label_source: LabelSource
    scenario_id: str  #This is to give every row a scenario_id and split by scenario, so the test set contains scenarios the model has never seen.
    split: Optional[Split] = None  # None until the dataset is split

    @model_validator(mode="after")
    def check_taxonomy_rules(self) -> "Message":

        # Rule 1: Contact sharing after booking must be labeled legit
        if (
            self.primary_label == PrimaryLabel.CONTACT_SHARING
            and self.booking_status not in PRE_BOOKING
        ):
            raise ValueError(
                "contact_sharing is only valid before booking. "
                "After booking, sharing contacts is normal and must be labeled legit."
            )

        # Rule 2: Hard negatives can only be legitimate messages
        if (
            self.hard_negative
            and self.primary_label != PrimaryLabel.LEGIT
        ):
            raise ValueError(
                "hard_negative=True is only allowed for legit messages."
            )

        # Rule 3: Test-set rows must have human-checked labels
        if (
            self.split == Split.TEST
            and self.label_source != LabelSource.HUMAN
        ):
            raise ValueError(
                "Test-set messages must have human-checked labels."
            )

        return self


def find_leaks(messages: list[Message]) -> list[str]:
    """Return every conversation_id or scenario_id that appears in more than one split.

    An empty list means the split is clean.
    """
    conversation_splits = {}
    scenario_splits = {}

    for message in messages:
        conversation_splits.setdefault(message.conversation_id, set()).add(message.split)
        #set default checks for the conversation_id as key if not there adds a set , then adds message.split -->{c1:{train,test}}

        # Track which splits each scenario appears in
        scenario_splits.setdefault(message.scenario_id, set()).add(message.split) #similarly {s1 : {train}}

    leaks = []

    # Find conversations appearing in multiple splits
    for conversation_id, splits in conversation_splits.items():
        if len(splits) > 1:
            leaks.append(conversation_id)

    # Find scenarios appearing in multiple splits
    for scenario_id, splits in scenario_splits.items():
        if len(splits) > 1:
            leaks.append(scenario_id)

    return leaks


