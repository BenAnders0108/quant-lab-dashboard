"""Liest die Ergebnisdateien der Quant-Lab-Ablage (Format: Regelwerk Kapitel 13)."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist

import pandas as pd

URTEIL_RANG = ["Kandidat", "Prüfung offen", "Baustein", "Baustein (Prüfung offen)",
               "Vorauswahl Holdout (Spur B)", "nur neutrale Rechnung bestanden", "verworfen"]

KRITERIEN = {
    "expectancy_netto_r": ("Netto-Expectancy je Trade", "R"),
    "expectancy_doppelte_kosten_r": ("Expectancy bei doppelten Kosten", "R"),
    "trades": ("Trades über die gewerteten Testjahre", ""),
    "untere_95_r": ("Untere 95-%-Grenze der Expectancy", "R"),
    "negative_testjahre": ("Negative Testjahre (höchstens)", ""),
    "schlechtestes_testjahr_r": ("Schlechtestes Testjahr", "R"),
    "r_pro_jahr": ("R netto pro Jahr", "R"),
    "jahresertrag_vs_max_drawdown": ("Jahresertrag gegen max. Drawdown", "R"),
    "psr": ("PSR", "%"),
    "dsr": ("Deflated Sharpe Ratio", "%"),
    "placebo_quantil": ("Placebo-Läufe geschlagen", "%"),
    "halten": ("Halten im selben Zeitfenster geschlagen", ""),
    "pruefer": ("Prüfer", ""),
}


def _json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@dataclass
class Test:
    session: str
    test_id: str
    titel: str
    ordner: Path
    art: str                      # 'bewertung' | 'screening'
    registrierung: dict
    manifest: dict | None
    zusammenfassung: dict | None = None
    screening_bericht: dict | None = None
    bestaetigung: dict | None = None
    urteile: dict = field(default_factory=dict)   # Markt -> Urteil

    @property
    def urteil(self) -> str:
        if self.zusammenfassung:
            return self.zusammenfassung.get("urteil", "")
        if self.screening_bericht:
            return "Screening"
        return ""

    @property
    def versuche(self) -> dict | None:
        q = self.zusammenfassung or self.screening_bericht or {}
        return q.get("versuche")


def tests(root: Path) -> list[Test]:
    erg = []
    for reg in sorted((root / "sessions").glob("*/*/registrierung.json")):
        ordner = reg.parent
        r = _json(reg)
        zus = _json(ordner / "zusammenfassung.json")
        scr = _json(ordner / "screening_bericht.json")
        t = Test(session=ordner.parent.name, test_id=r["test_id"], titel=r.get("titel", ""),
                 ordner=ordner, art="screening" if scr and not zus else "bewertung",
                 registrierung=r, manifest=_json(ordner / "manifest.json"),
                 zusammenfassung=zus, screening_bericht=scr,
                 bestaetigung=_json(ordner / "bestaetigung.json"))
        if zus:
            t.urteile = {m: e.get("urteil", "") for m, e in zus.get("maerkte", {}).items()}
        erg.append(t)
    return sorted(erg, key=lambda t: t.test_id)


def versuche(root: Path) -> pd.DataFrame:
    p = root / "register" / "versuche.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def letzte_versuchszahl(alle: list[Test]) -> dict | None:
    for t in reversed(alle):
        if t.versuche:
            return t.versuche
    return None


def tabelle(ordner: Path, name: str) -> pd.DataFrame:
    p = ordner / name
    if not p.exists():
        return pd.DataFrame()
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def kriterien_tabelle(pruefung: dict) -> pd.DataFrame:
    zeilen = []
    for k, v in pruefung.items():
        name, einheit = KRITERIEN.get(k, (k, ""))
        zeilen.append({"Kriterium": name, "Wert": _fmt(v.get("wert"), einheit),
                       "Schwelle": _fmt(v.get("schwelle"), einheit),
                       "Erfüllt": "✓ ja" if v.get("bestanden") else "✗ nein"})
    return pd.DataFrame(zeilen)


def _fmt(x, einheit):
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "ja" if x else "nein"
    if isinstance(x, str):
        return x
    if isinstance(x, float) and math.isnan(x):
        return "–"
    if einheit == "%":
        return f"{x * 100:.1f} %".replace(".", ",")
    if isinstance(x, int):
        return f"{x:,}".replace(",", ".")
    return f"{x:+.3f}".replace(".", ",") if einheit == "R" else f"{x:.3f}".replace(".", ",")


def zufalls_latte_jahr(n: float, testtage: int) -> float:
    """Erwartetes Maximum der Jahres-Sharpe von n Strategien ohne Edge (Bailey/López de Prado),
    Streuung 1/(T−1) wie im Regelwerk Kapitel 10."""
    if n < 2:
        return 0.0
    g = 0.5772156649
    z = NormalDist()
    e_max = (1 - g) * z.inv_cdf(1 - 1 / n) + g * z.inv_cdf(1 - 1 / (n * math.e))
    return e_max * math.sqrt(1 / (testtage - 1)) * math.sqrt(252)


def parameter_spalten(df: pd.DataFrame) -> pd.DataFrame:
    """Klappt die JSON-Spalte 'parameter' in einzelne Spalten auf."""
    if "parameter" not in df or df.empty:
        return df
    p = pd.json_normalize(df["parameter"].map(json.loads)).set_index(df.index)
    return pd.concat([df.drop(columns="parameter"), p], axis=1)


def session_berichte(root: Path) -> list[dict]:
    """sessions/<Session>/session_bericht.json, neueste Session zuerst."""
    erg = []
    for p in sorted((root / "sessions").glob("*/session_bericht.json"), reverse=True):
        d = _json(p)
        if d:
            erg.append(d)
    return erg
