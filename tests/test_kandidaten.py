import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dashboard import kandidaten as K


def _ablage(tmp: Path, ordner="holdout_und_forward_2026-12-13", forward=False) -> Path:
    """Kleine Ablage: zwei Strategien, sechs Handelstage, Forward-Start am 05.01.2026."""
    o = tmp / "sessions" / "S004" / ordner
    o.mkdir(parents=True)
    (tmp / "register").mkdir(exist_ok=True)
    tage = ["2025-12-29", "2025-12-30", "2025-12-31", "2026-01-02"]
    z = lambda d, s, ri, r, g="Stop": {"datum": d, "strategie": s, "markt": s[-2:],  # noqa: E731
                                       "richtung": ri, "einstieg": "09:35", "ausstieg": "15:59",
                                       "grund": g, "r_netto": r, "r_doppelte_kosten": r - 0.05}
    rows = [z("2025-12-29", "S004-T01-V1|NQ", "long", 2.0, "Ziel"),
            z("2025-12-30", "S004-T01-V1|NQ", "short", -1.0),
            z("2025-12-30", "S004-T02-V2|ES", "long", -1.0),
            z("2025-12-31", "S004-T02-V2|ES", "long", 0.5, "Zeit"),
            z("2026-01-02", "S004-T01-V1|NQ", "long", 1.0, "Zeit")]
    if forward:
        rows += [z("2026-01-05", "S004-T01-V1|NQ", "long", 1.5, "Zeit"),
                 z("2026-01-06", "S004-T02-V2|ES", "long", -1.0)]
        tage += ["2026-01-05", "2026-01-06"]
    (o / "kandidaten_trades.json").write_text(json.dumps({"rows": rows, "meta": []}))
    (o / "kandidaten_handelstage.json").write_text(
        json.dumps({"rows": [{"datum": d} for d in tage]}))
    band = {str(n): {"p01": -5 + n / 20, "p05": n / 20, "p50": n / 4, "p95": n / 2,
                     "n_trades": n} for n in (2, 4, 6)}
    (o / "forward_einfrierung.json").write_text(json.dumps({
        "start": "2026-01-05", "glieder": {"S004-T02-V2|ES": {}, "S004-T01-V1|NQ": {}},
        "band": band, "regel": "x"}))
    return tmp


def test_lesen_trennt_rueckschau_und_forward(tmp_path):
    k = K.lesen(_ablage(tmp_path, forward=True))
    assert k.strategien == ["S004-T02-V2|ES", "S004-T01-V1|NQ"]      # Reihenfolge eingefroren
    tr, ht = k.rueckschau()
    assert len(tr) == 5 and ht.datum.max() == pd.Timestamp("2026-01-02")
    ftr, fht = k.forward()
    assert len(ftr) == 2 and len(fht) == 2


def test_lesen_nimmt_neuesten_ordner(tmp_path):
    _ablage(tmp_path)
    _ablage(tmp_path, ordner="forward_2027-01-15", forward=True)
    assert K.lesen(tmp_path).ordner.name == "forward_2027-01-15"


def test_lesen_ohne_dateien(tmp_path):
    (tmp_path / "sessions").mkdir()
    assert K.lesen(tmp_path) is None


def test_kennzahlen_wie_artefakt(tmp_path):
    k = K.lesen(_ablage(tmp_path))
    tr, ht = k.rueckschau()
    kz = K.kennzahlen(tr, ht)
    # Tage: +2, -2, +0,5, +1  -> kumuliert 2, 0, 0,5, 1,5 -> Rückgang vom Hoch -2
    r = np.array([2.0, -2.0, 0.5, 1.0])
    assert kz["summe_r"] == pytest.approx(1.5)
    assert kz["exp_r"] == pytest.approx(0.3)
    assert kz["trefferquote"] == pytest.approx(0.6)
    assert kz["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(252))
    assert kz["max_rueckgang"] == pytest.approx(-2.0)
    assert kz["trades_jahr"] == pytest.approx(5 / (4 / 365.25))
    # Monate: Dez 2025 +0,5, Jan 2026 +1
    assert kz["pos_monate"] == 1.0 and kz["schlechtester_monat"] == "Dezember 2025"


def test_portfolio_ist_summe_der_strategien(tmp_path):
    k = K.lesen(_ablage(tmp_path))
    tr, ht = k.rueckschau()
    nur = tr[tr.strategie == "S004-T02-V2|ES"]
    t = K.tage(nur, ht)
    assert list(t.r) == [0.0, -1.0, 0.5, 0.0]          # Tage ohne Trade zählen mit 0
    assert K.kennzahlen(nur, ht)["max_rueckgang"] == pytest.approx(-1.0)


def test_vordefinierte_portfolios(tmp_path):
    k = K.lesen(_ablage(tmp_path))
    tr, ht = k.rueckschau()
    v = K.vordefinierte(k, K.je_strategie(tr, ht))
    assert v["Alle 10 (im Forward-Test)"] == k.eingefroren
    assert v["Nur NQ"] == ["S004-T01-V1|NQ"]
    assert v["Nur Long"] == ["S004-T02-V2|ES"]           # V1 handelt auch Short


def test_tabellen(tmp_path):
    k = K.lesen(_ablage(tmp_path))
    tr, ht = k.rueckschau()
    t = K.tage(tr, ht)
    m = K.monatstabelle(t)
    assert m.loc["2025", "Dez"] == pytest.approx(0.5) and m.loc["2026", "Jahr"] == pytest.approx(1)
    assert pd.isna(m.loc["2026", "Feb"])
    sj = K.strategie_jahr(tr, t)
    assert sj.loc["T01-V1 NQ", "Gesamt"] == pytest.approx(2.0)
    a = K.ausstiege(tr).set_index("Ausstieg")
    assert a.loc["Stop", "Trades"] == 2 and a.Anteil.sum() == pytest.approx(1)
    c = K.korrelation(tr, ht)
    assert c.shape == (2, 2) and c.iloc[0, 0] == pytest.approx(1)


def test_forward_stand(tmp_path):
    k = K.lesen(_ablage(tmp_path, forward=True))
    f = K.forward_stand(k)
    assert f["trades"] == 2 and f["summe_r"] == pytest.approx(0.5)
    assert f["status"].startswith("läuft")
    assert f["band"]["p50"] == pytest.approx(0.5)        # n = 2 -> p50 = 2/4
    leer = K.forward_stand(K.lesen(_ablage(tmp_path / "x")))
    assert leer["trades"] == 0 and leer["status"] == "noch keine Forward-Trades"


def test_band_zwischenwerte():
    band = pd.DataFrame({"n": [20, 40], "p01": [-10, -20], "p05": [0, 0], "p50": [4, 8],
                         "p95": [10, 20]})
    assert K.band_bei(band, 10) is None
    assert K.band_bei(band, 30)["p50"] == pytest.approx(6)
    assert K.band_bei(band, 100)["p50"] == pytest.approx(8)
