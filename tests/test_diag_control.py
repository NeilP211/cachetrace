import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("diag_control", ROOT / "tools" / "diag_control.py")
dc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dc)


def test_paired_sums_leave_out_calls_without_a_partner():
    # Exact calls 0, 1, 2 (call 1 is a retry with no partner); reconstructed calls 0, 1, 2, of
    # which the last is a closing note no model call produced.
    s = dc.paired_sums([10, 12, 20], [0, 10, 10], [10, 20, 30], [0, 10, 20], [0, None, 1])
    assert s == {
        "prompt_exact": 30,
        "cached_exact": 10,
        "prompt_recon": 30,
        "cached_recon": 10,
        "pairs": 2,
        "unpaired_exact_calls": 1,
        "unpaired_exact_prompt": 12,
        "unpaired_recon_calls": 1,
        "unpaired_recon_prompt": 30,
    }
    assert dc.ratios(s) == {"U_ratio": 1.0, "cost_ratio_r0.1": 1.0, "total_ratio": 1.0}


def test_cost_ratio_by_hand():
    s = {"prompt_exact": 100, "cached_exact": 50, "prompt_recon": 100, "cached_recon": 80}
    assert dc.ratios(s)["U_ratio"] == pytest.approx(2.5)
    assert dc.ratios(s)["cost_ratio_r0.1"] == pytest.approx(55 / 28)


def test_diagnostic_file_is_labelled_and_no_claim_reads_it():
    doc = json.loads((ROOT / "results/main/diag_h1b_control.json").read_text())
    assert doc["preregistered"] is False
    assert "diag_h1b_control" not in (ROOT / "paper/claims.yaml").read_text()
