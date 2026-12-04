
from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detect.data import PAIRS_PATH, load_minimal_pairs
from detect.inputs import add_input_text, build_input_text

ROW = {
    "sender_role": "host",
    "booking_status": "inquiry",
    "language": "en",
    "text": "call me on 5123456789",
    "turn_index": 3,
    # annotation fields: must NEVER reach the model input
    "primary_label": "LEAK_LABEL",
    "urgency_pressure": "LEAK_URGENCY",
    "hard_negative": "LEAK_HARDNEG",
    "obfuscated": "LEAK_OBF",
    "scenario_id": "LEAK_SCENARIO",
}


def test_format():
    assert build_input_text(ROW) == "[host][inquiry] call me on 5123456789"


def test_no_annotation_leaks_into_input():
    out = build_input_text(ROW)
    assert "LEAK" not in out


def test_missing_value_does_not_crash():
    row = {**ROW, "booking_status": None}
    assert build_input_text(row).startswith("[host][None]")


@pytest.mark.skipif(not Path(PAIRS_PATH).exists(), reason="minimal pairs file not present")
def test_every_minimal_pair_has_distinct_inputs():
    pairs = add_input_text(load_minimal_pairs())
    sizes = pairs.groupby("pair_id").size()
    assert (sizes == 2).all(), f"pairs without exactly 2 rows: {list(sizes[sizes != 2].index)}"
    distinct = pairs.groupby("pair_id")["input_text"].nunique()
    assert (distinct == 2).all(), f"identical inputs: {list(distinct[distinct != 2].index)}"