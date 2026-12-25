from pathlib import Path

import pytest

from shantui_obf.dataset import load_csv


ROOT = Path(__file__).resolve().parents[4]
CSV = ROOT / "Reports" / "coordination_run1.csv"


@pytest.mark.skipif(not CSV.exists(), reason="public Unity report is not present")
def test_existing_agx_report_yields_loading_trajectory():
    trajectories = load_csv(CSV)
    assert len(trajectories) == 3
    assert all(t.observations.shape[1] == 6 for t in trajectories)
    assert all(t.actions.shape[1] == 3 for t in trajectories)
    assert all(t.final_mass_kg > 500. for t in trajectories)
