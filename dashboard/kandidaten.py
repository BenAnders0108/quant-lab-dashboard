"""Kandidaten aus Session 004 und Portfolios daraus.

Liest kandidaten_trades.json, kandidaten_handelstage.json und forward_einfrierung.json aus der
Ablage (sessions/<Session>/<Ordner>/) und rechnet Portfolios mit gleichem Risiko je Strategie:
1 R je Trade, Tagesergebnis = Summe der Trades des Tages, Tage ohne Trade zählen mit 0.

Wichtig: Die Kandidaten wurden im Holdout 2025–2026 ausgewählt. Alles vor dem Start des
Forward-Tests ist Rückschau. Trades ab dem Start (forward_einfrierung.json, „start“) werden
getrennt ausgewiesen und gehen nicht in die Rückschau ein.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

HOLDOUT_START = pd.Timestamp("2025-01-01")
MONATE = ["Jan", "Feb", "Mär", "Apr", "Mai", "Jun", "Jul", "Aug", "Sep", "Okt", "Nov", "Dez"]
MONATE_LANG = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August",
               "September", "Oktober", "November", "Dezember"]
HAEUFIG_AB = 50                      # Trades je Jahr

# Name und Regel in Worten je Strategie (aus der Portfolio-Auswertung zu Session 004).
# Stop jeweils als Anteil der durchschnittlichen Tagesspanne der letzten 14 Handelstage.
BESCHREIBUNG = {
    "S004-T01-V2607|NQ": (
        "Nachtspanne verlassen um 11:30",
        "Liegt NQ um 11:30 über dem Hoch der Nachtsitzung, Long; unter ihrem Tief, Short. "
        "Stop 30 %, Ziel 2 R, sonst Ausstieg 15:59."),
    "S004-T04-V161|NQ": (
        "Vormittags-Momentum im Aufwärtstrend",
        "Steht NQ um 11:00 über dem Eröffnungskurs, Long. Nur wenn der Vortag über dem "
        "200-Tage-Durchschnitt schloss. Stop 30 %, Ziel 2 R, sonst Ausstieg 15:00."),
    "S004-T02-V979|NQ": (
        "Volumenschub nach engem Vortag",
        "Erste Minute zwischen 09:30 und 10:00 mit mehr als doppeltem üblichem Volumen: Einstieg "
        "in Richtung dieser Kerze. Nur nach einem engen Vortag. Stop 15 %, Ziel 2 R, sonst 15:59."),
    "S004-T04-V8549|NQ": (
        "Montags-Long im Aufwärtstrend",
        "Jeden Montag Long zur Eröffnung 09:30, wenn der Vortag über dem 200-Tage-Durchschnitt "
        "schloss. Stop 60 %, kein Ziel, Ausstieg 15:59. Ähnelt dem Montags-Long aus Session 001."),
    "S004-T03-V1620|NQ": (
        "Relative Stärke gegen den Dow",
        "Um 09:35: Ist NQ seit der Eröffnung stärker gelaufen als YM (gemessen an der jeweiligen "
        "Tagesspanne), Long; schwächer, Short. Stop 15 %, kein Ziel, Ausstieg 15:59. Handelt fast "
        "täglich."),
    "S003-T01-V902|NQ": (
        "Über dem VWAP um 11:00",
        "Liegt NQ um 11:00 über dem VWAP seit 09:30, Long. Stop 15 %, kein Ziel, Ausstieg 15:59."),
    "S004-T01-V6282|NQ": (
        "Ausbruch über das Nachthoch nach ruhiger Nacht",
        "Erster Minutenschluss über dem Nachthoch bis 10:00, Long. Nur wenn das Nachtvolumen unter "
        "80 % des Schnitts der letzten 20 Tage lag. Stop 15 %, kein Ziel, Ausstieg 15:59."),
    "S004-T03-V1984|ES": (
        "ES gegen den Dow: eigene Richtung",
        "Um 10:00: Laufen ES und YM seit der Eröffnung in entgegengesetzte Richtungen, Einstieg in "
        "Richtung des ES. Stop 15 %, kein Ziel, Ausstieg 15:59."),
    "S004-T06-V2200|NQ": (
        "Ausbruch aus der Vormittagsspanne im Abwärtstrend",
        "Spanne von 09:30 bis 10:59; erster Schluss darüber bis 13:00, Long. Nur wenn der Vortag "
        "unter dem 200-Tage-Durchschnitt schloss. Stop 30 %, Ziel 1 R, sonst 15:59."),
    "S004-T01-V2990|ES": (
        "Über dem Nachthoch nach enger, ruhiger Nacht",
        "Liegt ES um 11:30 über dem Nachthoch, Long. Nur wenn die Nacht eng (Spanne unter 70 %) "
        "und ruhig (Volumen unter 80 %) war. Stop 30 %, kein Ziel, Ausstieg 15:59."),
}


def kurz(strategie: str) -> str:
    """'S004-T03-V1620|NQ' -> 'T03-V1620 NQ', 'S003-T01-V902|NQ' -> 'S3 T01-V902 NQ'."""
    return strategie.replace("S004-", "").replace("S003-", "S3 ").replace("|", " ")


# ----------------------------------------------------------------------------- Lesen
@dataclass
class Kandidaten:
    ordner: Path
    trades: pd.DataFrame            # alle Trades, auch ab Forward-Start
    handelstage: pd.DataFrame       # Spalte datum (Timestamp), alle Handelstage
    einfrierung: dict | None
    forward_start: pd.Timestamp | None

    @property
    def strategien(self) -> list[str]:
        """Reihenfolge: wie eingefroren, sonst wie in den Trades."""
        alle = list(dict.fromkeys(self.trades.strategie))
        if self.einfrierung:
            eing = [g for g in self.einfrierung.get("glieder", {}) if g in alle]
            return eing + [s for s in alle if s not in eing]
        return alle

    @property
    def eingefroren(self) -> list[str]:
        return list((self.einfrierung or {}).get("glieder", {}))

    def rueckschau(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Trades und Handelstage vor dem Forward-Start (bei der Auswahl bekannt)."""
        if self.forward_start is None:
            return self.trades, self.handelstage
        return (self.trades[self.trades.datum < self.forward_start],
                self.handelstage[self.handelstage.datum < self.forward_start])

    def forward(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Trades und Handelstage ab dem Forward-Start."""
        if self.forward_start is None:
            return self.trades.iloc[0:0], self.handelstage.iloc[0:0]
        return (self.trades[self.trades.datum >= self.forward_start],
                self.handelstage[self.handelstage.datum >= self.forward_start])


def _datum_im_namen(p: Path) -> str:
    m = re.search(r"\d{4}-\d{2}-\d{2}", p.parent.name)
    return m.group(0) if m else ""


def _neueste(root: Path, name: str) -> Path | None:
    """Neueste Datei `name` unter sessions/*/*/: nach Datum im Ordnernamen, dann Session."""
    treffer = list((root / "sessions").glob(f"*/*/{name}"))
    if not treffer:
        return None
    return max(treffer, key=lambda p: (_datum_im_namen(p), p.parent.parent.name, p.parent.name))


def _zeilen(p: Path) -> pd.DataFrame:
    d = json.loads(p.read_text(encoding="utf-8"))
    return pd.DataFrame(d["rows"] if isinstance(d, dict) else d)


def lesen(root: Path) -> Kandidaten | None:
    """Liest den neuesten Stand der Kandidaten-Dateien. None, wenn keine da sind."""
    p_tr = _neueste(root, "kandidaten_trades.json")
    if p_tr is None:
        return None
    ordner = p_tr.parent
    tr = _zeilen(p_tr)
    tr["datum"] = pd.to_datetime(tr["datum"])
    for s in ("r_netto", "r_doppelte_kosten"):
        tr[s] = pd.to_numeric(tr[s], errors="coerce")
    tr = tr.sort_values(["datum", "einstieg"], kind="stable").reset_index(drop=True)
    p_ht = ordner / "kandidaten_handelstage.json"
    if not p_ht.exists():
        p_ht = _neueste(root, "kandidaten_handelstage.json")
    if p_ht is not None:
        ht = _zeilen(p_ht)[["datum"]]
        ht["datum"] = pd.to_datetime(ht["datum"])
    else:                                   # Notbehelf: nur Tage mit Trade
        ht = pd.DataFrame({"datum": tr.datum.unique()})
    # Tage mit Trade, die in der Handelstag-Liste fehlen (z. B. neue Forward-Trades), ergänzen
    ht = (pd.concat([ht, pd.DataFrame({"datum": tr.datum.unique()})])
          .drop_duplicates().sort_values("datum").reset_index(drop=True))
    p_ein = ordner / "forward_einfrierung.json"
    if not p_ein.exists():
        p_ein = _neueste(root, "forward_einfrierung.json")
    ein = json.loads(p_ein.read_text(encoding="utf-8")) if p_ein else None
    start = pd.Timestamp(ein["start"]) if ein and ein.get("start") else None
    return Kandidaten(ordner=ordner, trades=tr, handelstage=ht, einfrierung=ein,
                      forward_start=start)


# ----------------------------------------------------------------------------- Rechnen
def jahre_spanne(handelstage: pd.DataFrame) -> float:
    if len(handelstage) < 2:
        return float("nan")
    return (handelstage.datum.iloc[-1] - handelstage.datum.iloc[0]).days / 365.25


def tage(trades: pd.DataFrame, handelstage: pd.DataFrame) -> pd.DataFrame:
    """Je Handelstag: r (Summe aller Trades), kum, rueckgang (Abstand zum bisherigen Hoch)."""
    r = trades.groupby("datum").r_netto.sum().reindex(handelstage.datum, fill_value=0.0)
    kum = r.cumsum()
    return pd.DataFrame({"datum": handelstage.datum.to_numpy(), "r": r.to_numpy(),
                         "kum": kum.to_numpy(), "rueckgang": (kum - kum.cummax()).to_numpy()})


def _sharpe(r: pd.Series) -> float:
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(252)) if sd and sd > 0 else float("nan")


def _rueckgang(r: pd.Series) -> float:
    kum = r.cumsum()
    return float((kum - kum.cummax()).min()) if len(kum) else float("nan")


def monate(t: pd.DataFrame) -> pd.Series:
    """Summe R je Kalendermonat (Index: Periode)."""
    return t.groupby(t.datum.dt.to_period("M")).r.sum()


def kennzahlen(trades: pd.DataFrame, handelstage: pd.DataFrame) -> dict:
    """Kennzahlen eines Portfolios. trades: nur die Trades der gewählten Strategien."""
    t = tage(trades, handelstage)
    r = trades.r_netto
    m = monate(t)
    jahre = jahre_spanne(handelstage)
    serie = maxserie = 0
    for x in m:
        serie = serie + 1 if x < 0 else 0
        maxserie = max(maxserie, serie)
    schlecht = m.idxmin() if len(m) else None
    return {
        "strategien": trades.strategie.nunique(),
        "trades": len(r),
        "trades_jahr": len(r) / jahre if jahre else float("nan"),
        "summe_r": float(r.sum()),
        "exp_r": float(r.mean()) if len(r) else float("nan"),
        "exp_doppelt": float(trades.r_doppelte_kosten.mean()) if len(r) else float("nan"),
        "trefferquote": float((r > 0).mean()) if len(r) else float("nan"),
        "r_jahr": float(r.sum()) / jahre if jahre else float("nan"),
        "sharpe": _sharpe(t.r),
        "max_rueckgang": float(t.rueckgang.min()) if len(t) else float("nan"),
        "pos_monate": float((m > 0).mean()) if len(m) else float("nan"),
        "minus_serie": maxserie,
        "schlechtester_monat_r": float(m.min()) if len(m) else float("nan"),
        "schlechtester_monat": (f"{MONATE_LANG[schlecht.month - 1]} {schlecht.year}"
                                if schlecht is not None else "–"),
    }


def je_strategie(trades: pd.DataFrame, handelstage: pd.DataFrame) -> pd.DataFrame:
    jahre = jahre_spanne(handelstage)
    g = trades.groupby("strategie")
    d = pd.DataFrame({"trades": g.size(), "summe_r": g.r_netto.sum(), "exp_r": g.r_netto.mean(),
                      "trefferquote": g.r_netto.apply(lambda x: (x > 0).mean()),
                      "anteil_long": g.richtung.apply(lambda x: (x == "long").mean())})
    d["trades_jahr"] = d.trades / jahre
    d["markt"] = [s.split("|")[-1] for s in d.index]
    return d


def kurven_je_strategie(trades: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Kumulierte R je Strategie an ihren Handelstagen."""
    out = {}
    for s, g in trades.groupby("strategie", sort=False):
        r = g.groupby("datum").r_netto.sum()
        out[s] = pd.DataFrame({"datum": r.index, "kum": r.cumsum().to_numpy()})
    return out


def vordefinierte(k: Kandidaten, js: pd.DataFrame) -> dict[str, list[str]]:
    """Vordefinierte Portfolios; Gruppen nach Trades/Jahr und Richtung aus den Daten."""
    alle = k.strategien
    eing = [s for s in k.eingefroren if s in alle] or alle
    return {
        "Alle 10 (im Forward-Test)": eing,
        "Nur NQ": [s for s in alle if js.loc[s, "markt"] == "NQ"],
        "Ohne Relative Stärke gegen den Dow (T03-V1620)":
            [s for s in alle if s != "S004-T03-V1620|NQ"],
        "Nur Long": [s for s in alle if js.loc[s, "anteil_long"] == 1.0],
        f"Häufige (ab {HAEUFIG_AB} Trades/Jahr)":
            [s for s in alle if js.loc[s, "trades_jahr"] >= HAEUFIG_AB],
        f"Seltene (unter {HAEUFIG_AB} Trades/Jahr)":
            [s for s in alle if js.loc[s, "trades_jahr"] < HAEUFIG_AB],
    }


def jahrestabelle(trades: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    zeilen = []
    for jahr, tj in t.groupby(t.datum.dt.year):
        tr = trades[trades.datum.dt.year == jahr].r_netto
        m = monate(tj)
        zeilen.append({"Jahr": str(jahr), "Trades": len(tr),
                       "Ø R": tr.mean() if len(tr) else np.nan,
                       "Treffer": (tr > 0).mean() if len(tr) else np.nan,
                       "Summe R": tr.sum(), "Sharpe": _sharpe(tj.r),
                       "Rückgang": _rueckgang(tj.r), "Pos. Monate": (m > 0).mean()})
    return pd.DataFrame(zeilen)


def monatstabelle(t: pd.DataFrame) -> pd.DataFrame:
    """Jahre × Monate (Summe R) plus Jahressumme; Monate ohne Handelstage leer."""
    m = monate(t)
    d = pd.DataFrame({"jahr": m.index.year, "monat": m.index.month, "r": m.to_numpy()})
    tab = d.pivot(index="jahr", columns="monat", values="r").reindex(columns=range(1, 13))
    tab.columns = MONATE
    tab["Jahr"] = tab[MONATE].sum(axis=1, min_count=1)
    tab.index = tab.index.astype(str)
    tab.index.name = "Jahr"
    return tab


def strategie_jahr(trades: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    jahre = sorted(t.datum.dt.year.unique())
    tab = (trades.assign(jahr=trades.datum.dt.year)
           .pivot_table(index="strategie", columns="jahr", values="r_netto", aggfunc="sum",
                        fill_value=0.0)
           .reindex(columns=jahre, fill_value=0.0))
    tab.columns = [str(j) for j in tab.columns]
    tab["Gesamt"] = tab.sum(axis=1)
    tab = tab.sort_values("Gesamt", ascending=False)
    tab.index = [kurz(s) for s in tab.index]
    tab.index.name = "Strategie"
    return tab


def korrelation(trades: pd.DataFrame, handelstage: pd.DataFrame) -> pd.DataFrame:
    """Pearson-Korrelation der Tagesergebnisse je Strategiepaar, 0 an Tagen ohne Trade."""
    tab = (trades.pivot_table(index="datum", columns="strategie", values="r_netto",
                              aggfunc="sum")
           .reindex(handelstage.datum).fillna(0.0))
    return tab.corr()


def ausstiege(trades: pd.DataFrame) -> pd.DataFrame:
    g = trades.groupby("grund").r_netto
    d = pd.DataFrame({"Trades": g.size(), "Ø R netto": g.mean()})
    d["Anteil"] = d.Trades / d.Trades.sum()
    d = d.sort_values("Trades", ascending=False).rename_axis("Ausstieg").reset_index()
    return d[["Ausstieg", "Trades", "Anteil", "Ø R netto"]]


# ----------------------------------------------------------------------------- Forward-Test
def band_tabelle(einfrierung: dict) -> pd.DataFrame:
    """Erwartungsband (Bootstrap der behaupteten Leistung) nach n Forward-Trades."""
    zeilen = [{"n": int(n), **{q: v[q] for q in ("p01", "p05", "p50", "p95")}}
              for n, v in (einfrierung.get("band") or {}).items()]
    return pd.DataFrame(zeilen).sort_values("n").reset_index(drop=True) if zeilen else \
        pd.DataFrame(columns=["n", "p01", "p05", "p50", "p95"])


def band_bei(band: pd.DataFrame, n: int) -> dict | None:
    """Band bei n Trades, linear zwischen den Stützstellen; unter der ersten Stütze None."""
    if band.empty or n < band.n.iloc[0]:
        return None
    n = min(n, int(band.n.iloc[-1]))
    return {q: float(np.interp(n, band.n, band[q])) for q in ("p01", "p05", "p50", "p95")}


def forward_stand(k: Kandidaten) -> dict:
    """Stand des Forward-Tests des eingefrorenen Portfolios nach der Abbruchregel in
    forward_einfrierung.json: Prüfung ab 60 Trades (Summe unter p01 -> abbrechen),
    Zwischenbericht bei 380, Entscheidung bei 760 (Summe ≥ p05 und Expectancy mit doppelten
    Kosten > 0)."""
    tr, ht = k.forward()
    tr = tr[tr.strategie.isin(k.eingefroren)]
    band = band_tabelle(k.einfrierung or {})
    n = len(tr)
    summe = float(tr.r_netto.sum())
    exp2 = float(tr.r_doppelte_kosten.mean()) if n else float("nan")
    entscheid_n = int(band.n.iloc[-1]) if not band.empty else 760
    b = band_bei(band, n)
    if n == 0:
        status = "noch keine Forward-Trades"
    elif n < 60:
        status = "läuft, Prüfung erst ab 60 Trades"
    elif b and summe < b["p01"]:
        status = "Abbruch: Summe unter dem 1-%-Band"
    elif n >= entscheid_n:
        b_e = band_bei(band, entscheid_n)
        bestanden = summe >= b_e["p05"] and exp2 > 0
        status = "Entscheidung: bestanden" if bestanden else "Entscheidung: verworfen"
    elif n >= 380:
        status = "läuft, Zwischenbericht fällig (ab 380 Trades)"
    else:
        status = "läuft, im Band"
    return {"trades": n, "summe_r": summe, "exp_r": float(tr.r_netto.mean()) if n else np.nan,
            "exp_doppelt": exp2, "band": b, "status": status, "entscheidung_bei": entscheid_n,
            "letzter_tag": ht.datum.max() if len(ht) else None, "trades_df": tr}
