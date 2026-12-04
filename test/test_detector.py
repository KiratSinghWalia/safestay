"""Tests for detect/detector.py. They need the saved model: run `uv run python -m detect.train` first."""
import pytest

from detect.train import MODEL_PATH

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="no saved model; run detect.train")


@pytest.fixture(scope="module")
def det():
    from detect.detector import Detector
    return Detector.load()


def test_output_shape(det):
    out = det.predict("hello, what time is check-in?", "guest", "confirmed")
    assert set(out) >= {"label", "probabilities", "scam_score", "action", "evidence", "has_evidence"}
    assert abs(sum(out["probabilities"].values()) - 1) < 0.01
    assert out["scam_score"] == pytest.approx(1 - out["probabilities"]["legit"], abs=0.002)


def test_action_follows_policy(det):
    assert det.action_for(det.allow_below - 0.01) == "allow"
    assert det.action_for(det.allow_below) == "review"
    if det.block_at is None:
        assert det.action_for(0.999) == "review"     # never auto-block


def test_evidence_is_attached(det):
    out = det.predict("pay me on ritu.stay@okaxis, saves the app fee", "host", "inquiry")
    assert out["evidence"]["upi_ids"] == ["ritu.stay@okaxis"]
    assert out["has_evidence"] is True