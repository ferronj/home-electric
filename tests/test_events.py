"""Event loading: cost fields must come back as floats (the sidebar crashes otherwise)."""

import json
from pathlib import Path

import pytest

from src.analysis.events import _to_float, load_events, save_events

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("17000", 17000.0),
        ("$4,200", 4200.0),
        (4200, 4200.0),
        (4200.5, 4200.5),
        (None, None),
        ("", None),
        ("n/a", None),
        (0, None),
    ],
)
def test_to_float(raw, expected):
    assert _to_float(raw) == expected


def test_load_events_coerces_string_and_int_costs(tmp_path):
    path = tmp_path / "events.json"
    path.write_text(json.dumps({"events": [
        {"name": "hp", "label": "Heat Pump", "date": "2024-11-06",
         "equipment_cost": "17000", "rebates": 2000},
        {"name": "wh", "label": "Water Heater", "date": "2025-08-28",
         "equipment_cost": None, "rebates": None},
    ]}))
    hp, wh = load_events(path)
    assert isinstance(hp.equipment_cost, float) and hp.equipment_cost == 17000.0
    assert isinstance(hp.rebates, float) and hp.rebates == 2000.0
    assert hp.net_cost == 15000.0
    assert wh.equipment_cost is None and wh.net_cost == 0.0


def test_repo_events_file_loads_as_floats():
    for event in load_events(REPO_ROOT / "data" / "events.json"):
        assert event.equipment_cost is None or isinstance(event.equipment_cost, float)
        assert event.rebates is None or isinstance(event.rebates, float)


def test_round_trip(tmp_path, sample_events):
    path = tmp_path / "events.json"
    save_events(sample_events, path)
    loaded = load_events(path)
    assert loaded[0].equipment_cost == 15000.0
    assert loaded[0].net_cost == 13000.0
