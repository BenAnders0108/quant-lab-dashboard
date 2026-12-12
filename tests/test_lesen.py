import json
from pathlib import Path

import pandas as pd

from dashboard import lesen


def _ablage(tmp: Path) -> Path:
    o = tmp / "sessions" / "S009" / "T01_x"
    o.mkdir(parents=True)
    (tmp / "register").mkdir()
    (o / "registrierung.json").write_text(json.dumps({"test_id": "S009-T01", "titel": "X",
                                                      "modus": "Standard"}))
    (o / "zusammenfassung.json").write_text(json.dumps({
        "urteil": "verworfen", "regelstand": "1.6",
        "versuche": {"roh": 10, "fuer_dsr": 7.0},
        "maerkte": {"NQ": {"urteil": "verworfen", "zielkriterium": {
            "trades": {"wert": 50, "schwelle": 100, "bestanden": False}}}}}))
    pd.DataFrame({"varianten_id": ["S009-T01-V000"], "session": ["S009"],
                  "test_id": ["S009-T01"]}).to_parquet(tmp / "register" / "versuche.parquet")
    return tmp


def test_liest_tests_und_versuche(tmp_path):
    root = _ablage(tmp_path)
    t = lesen.tests(root)
    assert len(t) == 1 and t[0].urteile == {"NQ": "verworfen"} and t[0].art == "bewertung"
    assert lesen.letzte_versuchszahl(t)["fuer_dsr"] == 7.0
    assert len(lesen.versuche(root)) == 1
    k = lesen.kriterien_tabelle(t[0].zusammenfassung["maerkte"]["NQ"]["zielkriterium"])
    assert k.iloc[0]["Erfüllt"].startswith("✗") and k.iloc[0]["Wert"] == "50"


def test_zufalls_latte_wie_engine():
    # Werte aus der Engine (Session 002): N 4274, 997 Tage → 1,84; 496 Tage → 2,60
    assert abs(lesen.zufalls_latte_jahr(4274, 997) - 1.835) < 0.01
    assert abs(lesen.zufalls_latte_jahr(4274, 496) - 2.603) < 0.01


def test_session_berichte(tmp_path):
    root = _ablage(tmp_path)
    (root / "sessions" / "S009" / "session_bericht.json").write_text(json.dumps({
        "session": "S009", "datum": "2026-12-12", "tests": []}))
    b = lesen.session_berichte(root)
    assert len(b) == 1 and b[0]["session"] == "S009"
