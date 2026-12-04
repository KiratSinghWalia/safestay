
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class EvidenceItem(BaseModel):
    """One piece of proof, quoted word for word from one message."""
    message_id: str
    quote: str = Field(min_length=1, max_length=300, description="exact words copied from that message")
    kind: Literal["phone", "upi_id", "email", "url", "wording"]
    # "wording" = no hard detail, only what was said (e.g. "apna number do")


class RuleCitation(BaseModel):
    """One policy rule the case may break, and why."""
    rule_id: str = Field(pattern=r"^[A-Z]+-\d{2}$")          # e.g. PAY-01
    why: str = Field(min_length=1, max_length=300, description="one sentence linking the evidence to the rule")
    message_ids: list[str] = Field(min_length=1)              # which messages show it


class Memo(BaseModel):
    case_id: str                                              # = conversation_id
    summary: str = Field(min_length=1, max_length=600, description="2-3 plain sentences: who asked what")
    evidence: list[EvidenceItem]
    rules: list[RuleCitation]                                 # can be empty: nothing broken
    risk_level: Literal["low", "medium", "high"]
    recommended_action: Literal["allow", "review"]            # no "block": the human decides (REVIEW-01)
    confidence_basis: Literal["evidence_found", "wording_only"]
    open_questions: list[str] = Field(default_factory=list, description="what the investigator should check")

    @model_validator(mode="after")
    def consistent(self) -> "Memo":
        hard = [e for e in self.evidence if e.kind != "wording"]
        if self.confidence_basis == "evidence_found" and not hard:
            raise ValueError("confidence_basis=evidence_found but no phone/upi_id/email/url evidence")
        if self.confidence_basis == "wording_only" and hard:
            raise ValueError("confidence_basis=wording_only but hard evidence is listed")
        if self.rules and self.recommended_action == "allow":
            raise ValueError("a rule is cited as broken but the action is allow")
        return self
