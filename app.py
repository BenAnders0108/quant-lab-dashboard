"""Quant-Lab Dashboard: zeigt die Ergebnisse aus der Ablage „Backtests / Quant-Lab“ an.

Es findet keine Edge und schreibt nichts. Verbindlich sind das Regelwerk und die Dateien in Drive.
Start lokal:  QUANTLAB_ABLAGE=/pfad/zur/ablage streamlit run app.py
"""
from __future__ import annotations

import hmac
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from dashboard import grafik, kandidaten, lesen, quelle

st.set_page_config(page_title="Quant-Lab", page_icon="📈", layout="wide")


def _secret(bereich: str, schluessel: str):
    try:
        return (st.secrets.get(bereich) or {}).get(schluessel)
    except Exception:                     # keine secrets.toml (lokal)
        return None


def zugang_pruefen():
    """Passwortschutz: Ist in den Secrets [zugang] passwort gesetzt, lädt das Dashboard erst nach
    richtiger Eingabe irgendetwas aus Drive. Ohne gesetztes Passwort (lokal) offen."""
    passwort = _secret("zugang", "passwort")
    if not passwort and _secret("drive", "register_id"):
        st.error("Drive ist eingerichtet, aber in den Secrets fehlt [zugang] passwort. "
                 "Ohne Passwort lädt das Dashboard nichts.")
        st.stop()
    if not passwort or st.session_state.get("zugang_ok"):
        return
    st.title("Quant-Lab")
    eingabe = st.text_input("Passwort", type="password")
    if eingabe:
        if hmac.compare_digest(eingabe.encode(), str(passwort).encode()):
            st.session_state["zugang_ok"] = True
            st.rerun()
        st.error("Passwort falsch.")
    st.stop()


zugang_pruefen()


@st.cache_resource(ttl=600, show_spinner="Lade Ablage aus Drive …")
def _drive_root(info_json: str, register_id: str, sessions_id: str) -> str:
    return str(quelle.drive_spiegeln(json.loads(info_json),
                                     {"register": register_id, "sessions": sessions_id}))


def ablage() -> Path:
    try:
        drive = st.secrets.get("drive")
    except Exception:                     # keine secrets.toml (lokal)
        drive = None
    if drive:
        info = drive["dienstkonto"]
        info_json = info if isinstance(info, str) else json.dumps(dict(info))
        return Path(_drive_root(info_json, drive["register_id"], drive["sessions_id"]))
    return quelle.lokaler_ordner(os.environ.get("QUANTLAB_ABLAGE", "ablage"))


try:
    ROOT = ablage()
except Exception as e:  # noqa: BLE001
    st.error(f"Ablage nicht erreichbar: {e}")
    st.stop()


@st.cache_data(ttl=600)
def _tests(root: str):
    return lesen.tests(Path(root))


@st.cache_data(ttl=600)
def _versuche(root: str):
    return lesen.versuche(Path(root))


@st.cache_data(ttl=600)
def _kandidaten(root: str):
    return kandidaten.lesen(Path(root))


TESTS = _tests(str(ROOT))
VERSUCHE = _versuche(str(ROOT))


def _zahl(x) -> str:
    return f"{x:,.0f}".replace(",", ".")


def _de(text: str) -> str:
    """Zahlformat deutsch: 1,234.5 -> 1.234,5."""
    return text.translate(str.maketrans(",.", ".,"))


def _r(x, stellen: int = 1) -> str:
    return "–" if x is None or pd.isna(x) else _de(f"{x:+,.{stellen}f}") + " R"


def _pz(x) -> str:
    return "–" if x is None or pd.isna(x) else f"{x * 100:.0f} %"


def _n(x, stellen: int = 2) -> str:
    return "–" if x is None or pd.isna(x) else _de(f"{x:,.{stellen}f}")


# ----------------------------------------------------------------------------- Seiten
def seite_uebersicht():
    st.title("Quant-Lab")
    st.caption("Ergebnisse aus der Ablage. Regeln: Google Doc „00 Quant-Lab Regelwerk und Ablauf“.")
    v = lesen.letzte_versuchszahl(TESTS) or {}
    urteile = [u for t in TESTS for u in t.urteile.values()]
    k = st.columns(5)
    k[0].metric("Versuche im Register (roh)", _zahl(len(VERSUCHE)))
    k[1].metric("Effektive Zahl für die DSR", _zahl(v.get("fuer_dsr", 0)),
                help="Größerer Wert aus hierarchischem Clustering und Partizipationsquote"
                     + (" · ab 5.000 Reihen aus einer Stichprobe hochgerechnet (geschätzt)"
                        if v.get("hierarchisch_geschaetzt") else ""))
    k[2].metric("Tests", len(TESTS))
    k[3].metric("Bausteine", sum(u.startswith("Baustein") for u in urteile))
    k[4].metric("Kandidaten", sum(u in ("Kandidat", "Prüfung offen") for u in urteile))

    zeilen = []
    for t in TESTS:
        z = {"Test": t.test_id, "Titel": t.titel, "Art": t.registrierung.get("modus", ""),
             "Regelstand": (t.zusammenfassung or {}).get("regelstand",
                                                         t.registrierung.get("regelstand")),
             "Varianten je Markt": t.registrierung.get("max_kombinationen"),
             "Urteil": t.urteil}
        for m in ("NQ", "ES"):
            z[m] = t.urteile.get(m, "–")
        zeilen.append(z)
    st.subheader("Tests")
    st.dataframe(pd.DataFrame(zeilen), hide_index=True, width="stretch")

    st.subheader("Was das Testen kostet")
    st.caption("Je mehr unabhängige Versuche im Register, desto höher die Sharpe Ratio, die eine "
               "Strategie für DSR 95 % braucht. Gerechnet mit der Streuung 1/(T−1) wie im "
               "Regelwerk Kapitel 10.")
    n = np.unique(np.geomspace(10, 30000, 120).astype(int))
    kurven = {"4 Testjahre (eigene Hypothese)": pd.DataFrame(
        {"n": n, "latte": [lesen.zufalls_latte_jahr(x, 997) for x in n]}),
        "2 Testjahre (aus Spur A)": pd.DataFrame(
        {"n": n, "latte": [lesen.zufalls_latte_jahr(x, 496) for x in n]})}
    st.plotly_chart(grafik.zufalls_latte(kurven, v.get("fuer_dsr")), width="stretch")


def seite_test():
    bew = [t for t in TESTS if t.art == "bewertung"]
    if not bew:
        st.info("Noch keine bewerteten Tests.")
        return
    wahl = st.selectbox("Test", bew, index=len(bew) - 1,
                        format_func=lambda t: f"{t.test_id} · {t.titel}")
    z = wahl.zusammenfassung
    st.title(f"{wahl.test_id} · {wahl.titel}")
    st.caption(f"Urteil: **{z['urteil']}** · Regelstand der Bewertung {z.get('regelstand')}"
               + (f" · {z['hinweis']}" if z.get("hinweis") else ""))
    with st.expander("Hypothese und Registrierung"):
        r = wahl.registrierung
        st.markdown(f"**Hypothese:** {r.get('hypothese', '')}")
        st.markdown(f"**Ökonomische Begründung:** {r.get('oekonomische_begruendung', '')}")
        st.markdown(f"**Grundversion:** `{json.dumps(r.get('grundversion'), ensure_ascii=False)}`")
        st.markdown(f"Registriert {r.get('datum')} · Prüfsumme `{r.get('sha256', '')[:16]}…`")

    kurve = lesen.tabelle(wahl.ordner, "kapitalkurve.csv")
    jahre = []
    for m, e in z["maerkte"].items():
        gewertet = set(e.get("testjahre", []))
        rob = e.get("robustheit", {})
        quelle_jahre = rob.get("je_testjahr_alle_ausgewiesen") or rob.get("je_testjahr") or []
        for j in quelle_jahre:
            jahre.append({"markt": m, "jahr": j["jahr"], "r_summe": j["r_summe"],
                          "trades": j["trades"], "gewertet": j["jahr"] in gewertet})
    alle_gewertet = sorted({j for e in z["maerkte"].values() for j in e.get("testjahre", [])})
    alle_wf = sorted({j for e in z["maerkte"].values()
                      for j in e.get("testjahre_walkforward", e.get("testjahre", []))})
    gewertet_ab = alle_gewertet[0] if alle_gewertet and alle_gewertet != alle_wf else None
    links, rechts = st.columns([3, 2])
    if not kurve.empty:
        links.plotly_chart(grafik.kapitalkurve(kurve, gewertet_ab), width="stretch")
        links.plotly_chart(grafik.drawdown(kurve, gewertet_ab), width="stretch")
    if jahre:
        rechts.plotly_chart(grafik.je_jahr(pd.DataFrame(jahre)), width="stretch")
        rechts.caption("Ausgefüllt = gewertet, nur Umriss = ausgewiesen, aber nicht gewertet "
                       "(z. B. Testjahre im Screening-Fenster).")

    for m, e in z["maerkte"].items():
        st.subheader(f"{m}: {e['urteil']}")
        d = e.get("dsr_details", {})
        p = e.get("placebo", {})
        rob = e.get("robustheit", {})
        k = st.columns(4)
        k[0].metric("Sharpe pro Jahr", f"{d.get('sharpe_jahr', float('nan')):.2f}".replace(".", ","),
                    help="Aus den Tagesrenditen der gewerteten Testjahre")
        k[1].metric("Zufalls-Latte", f"{d.get('zufalls_latte_jahr', float('nan')):.2f}"
                    .replace(".", ","), help=f"N = {_zahl(d.get('n_versuche_effektiv', 0))}, "
                                              f"{d.get('n_tage')} Testtage")
        k[2].metric("Placebo 5 / 50 / 95 %", f"{p.get('p05', 0):.0f} / {p.get('p50', 0):.0f} / "
                    f"{p.get('p95', 0):.0f} R", help=f"Strategie: {p.get('strategie_r', 0):.1f} R")
        o5 = rob.get("ohne_beste_5_prozent_expectancy_r")
        k[3].metric("Ohne beste 5 % der Trades",
                    "–" if o5 is None else f"{o5:+.3f} R".replace(".", ","))
        t1, t2, t3 = st.tabs(["Stufe Baustein", "Zielkriterium (Kandidat)", "Kandidat zusätzlich"])
        t1.dataframe(lesen.kriterien_tabelle(e["bausteinpruefung"]), hide_index=True,
                     width="stretch")
        t2.dataframe(lesen.kriterien_tabelle(e["zielkriterium"]), hide_index=True,
                     width="stretch")
        t3.dataframe(lesen.kriterien_tabelle(e["kandidatenpruefung"]), hide_index=True,
                     width="stretch")
        st.caption(f"Gewertete Testjahre: {', '.join(map(str, e.get('testjahre', [])))} · "
                   f"Herkunft: {e.get('herkunft', 'eigen')} · PBO {e.get('pbo', float('nan')):.2f}"
                   .replace(".", ",")
                   + f" · Siegerwechsel {rob.get('sieger_wechsel', '–')}")

    tr = lesen.tabelle(wahl.ordner, "trades.parquet")
    if not tr.empty:
        st.subheader("Trades der gewerteten Testjahre")
        tr["jahr"] = pd.to_datetime(tr.handelstag).dt.year
        spalten = st.columns(len(z["maerkte"]))
        for sp, (m, e) in zip(spalten, z["maerkte"].items()):
            t = tr[(tr.markt == m) & tr.jahr.isin(e.get("testjahre", []))]
            if t.empty:
                sp.caption(f"{m}: keine Trades in den gewerteten Jahren.")
                continue
            sp.plotly_chart(grafik.histogramm(
                t.r_netto, f"{m}: Ergebnis je Trade ({len(t)} Trades)", "R netto",
                farbe=grafik.MARKT_FARBE.get(m, "#257de0"), linie=float(t.r_netto.mean()),
                linie_text=f"Ø {t.r_netto.mean():+.2f} R".replace(".", ",")), width="stretch")
            gruende = (t.ausstiegsgrund.value_counts().rename_axis("Ausstieg")
                       .reset_index(name="Trades"))
            gruende["Ø R netto"] = gruende.Ausstieg.map(
                t.groupby("ausstiegsgrund").r_netto.mean()).round(3)
            sp.dataframe(gruende, hide_index=True, width="stretch")
        with st.expander("Alle Trades (alle Walk-Forward-Testjahre)"):
            st.dataframe(tr, hide_index=True, width="stretch")

    st.subheader("Walk-Forward")
    st.dataframe(lesen.tabelle(wahl.ordner, "walkforward.csv"), hide_index=True,
                 width="stretch")
    st.subheader("Alle Varianten (2019–2024, nur zur Einordnung)")
    st.dataframe(lesen.parameter_spalten(lesen.tabelle(wahl.ordner, "varianten.parquet")),
                 hide_index=True, width="stretch")


def seite_screening():
    scr = [t for t in TESTS if t.art == "screening"]
    if not scr:
        st.info("Noch kein Screening.")
        return
    wahl = st.selectbox("Screening", scr, index=len(scr) - 1,
                        format_func=lambda t: f"{t.test_id} · {t.titel}")
    b = wahl.screening_bericht
    st.title(f"{wahl.test_id} · {wahl.titel}")
    st.caption(f"Spur {b.get('spur')} · Screening-Fenster {b['screening_fenster'][0]}–"
               f"{b['screening_fenster'][1]} · {_zahl(b['kombinationen'])} Kombinationen je Markt")
    vf = lesen.tabelle(wahl.ordner, "screening_vorfilter.parquet")
    vf["gruppe"] = np.where(vf.treffer, "Treffer",
                            np.where(vf.vorfilter, "Vorfilter bestanden", "übrige"))
    k = st.columns(3)
    k[0].metric("Reihen", _zahl(len(vf)))
    k[1].metric("Vorfilter bestanden", _zahl(vf.vorfilter.sum()))
    k[2].metric("Treffer", _zahl(vf.treffer.sum()))
    stufen = [("Kombinationen × Märkte", len(vf)), ("Vorfilter bestanden", int(vf.vorfilter.sum())),
              ("Treffer (beste 5)", int(vf.treffer.sum()))]
    if wahl.bestaetigung:
        f = wahl.bestaetigung.get("freigabe_ben", {})
        erg = wahl.bestaetigung.get("ergebnis", [])
        stufen += [("Begründung von Ben freigegeben", len(f.get("freigegeben", []))),
                   ("Auf 2023–2024 bestätigt", sum(bool(r.get("bestaetigt")) for r in erg))]
    st.plotly_chart(grafik.trichter(stufen, "Weg der Ideen"), width="stretch")
    st.caption("Bestätigte Treffer laufen danach als eigener Test mit Registrierung weiter "
               "(Seite „Test“). Achse logarithmisch.")
    maerkte = st.multiselect("Markt", sorted(vf.markt.unique()), default=sorted(vf.markt.unique()))
    st.plotly_chart(grafik.screening_streuung(vf[vf.markt.isin(maerkte)]),
                    width="stretch")
    st.subheader("Vorfilter bestanden")
    best = lesen.parameter_spalten(vf[vf.vorfilter & vf.markt.isin(maerkte)].drop(
        columns=["gruppe"])).sort_values("expectancy_netto_r", ascending=False)
    st.dataframe(best, hide_index=True, width="stretch")
    if wahl.bestaetigung:
        st.subheader("Bestätigung")
        f = wahl.bestaetigung.get("freigabe_ben", {})
        st.markdown(f"**Von Ben freigegeben:** {', '.join(f.get('freigegeben', []))}  \n"
                    f"**Ohne tragende Begründung verworfen:** "
                    f"{', '.join(f.get('verworfen_ohne_begruendung', []))}")
        st.dataframe(pd.DataFrame(wahl.bestaetigung.get("ergebnis", [])), hide_index=True,
                     width="stretch")


@st.cache_data(ttl=600)
def _berichte(root: str):
    return lesen.session_berichte(Path(root))


def seite_sessions():
    st.title("Sessions")
    berichte = _berichte(str(ROOT))
    if not berichte:
        st.info("Noch keine Session-Berichte.")
        return
    wahl = st.selectbox("Session", berichte, format_func=lambda b: f"{b['session']} · {b['datum']}")
    st.caption(f"Regelstand {wahl.get('regelstand')} · {wahl.get('datum')}")
    st.markdown(wahl.get("zusammenfassung", ""))
    st.subheader("Tests")
    for t in wahl.get("tests", []):
        with st.container(border=True):
            st.markdown(f"**{t['test_id']} · {t['titel']}** — {t['urteil']}")
            st.markdown(t.get("kurz", ""))
    spalten = st.columns(3)
    for sp, (titel, schluessel) in zip(spalten, [("Entscheidungen", "entscheidungen"),
                                                  ("Learnings", "learnings"),
                                                  ("Offene Punkte", "offene_punkte")]):
        sp.subheader(titel)
        eintraege = wahl.get(schluessel, [])
        sp.markdown("\n".join(f"- {e}" for e in eintraege) if eintraege else "–")


def seite_register():
    st.title("Versuchs-Register")
    st.caption("Jede gerechnete Variante, auch jede verworfene. Grundlage der DSR.")
    if VERSUCHE.empty:
        st.info("Register leer.")
        return
    je = VERSUCHE.groupby(["session", "test_id"]).size().rename("Varianten").reset_index()
    st.dataframe(je, hide_index=True, width="stretch")
    st.subheader("Sharpe Ratio aller Versuche")
    st.caption("Jahres-Sharpe je Variante und Markt im jeweiligen Zeitraum laut Register "
               "(Screenings: nur Screening-Fenster). Die gestrichelte Linie ist die heutige "
               "Zufalls-Latte für die typische Zahl an Tagen der Session: So gut wäre das beste "
               "von N Ergebnissen ohne jede Edge.")
    v = lesen.letzte_versuchszahl(TESTS) or {}
    n_eff = v.get("fuer_dsr", 2)
    reg = VERSUCHE.copy()
    reg["latte_heute"] = [lesen.zufalls_latte_jahr(n_eff, int(t)) if t and t > 1 else np.nan
                          for t in reg.n_tage.fillna(0)]
    reg["ueber_latte"] = reg.sharpe_tag > reg.latte_heute
    sp = st.columns(reg.session.nunique())
    farben = ["#257de0", "#f47230", "#00b894"]
    for i, (sess, g) in enumerate(reg.groupby("session")):
        werte = g.sharpe_tag.dropna()
        latte = float(g.latte_heute.median()) if g.latte_heute.notna().any() else None
        sp[i].plotly_chart(grafik.histogramm(
            werte, f"Session {sess[1:]} ({len(werte):,} Reihen)".replace(",", "."),
            "Sharpe pro Jahr", farbe=farben[i % 3], linie=latte,
            linie_text=None if latte is None else f"Latte {latte:.2f}".replace(".", ",")),
            width="stretch")
    anzahl = int(reg.ueber_latte.sum())
    st.caption(f"Über ihrer heutigen Latte (N = {n_eff:,.0f}) liegen {anzahl} von "
               f"{reg.sharpe_tag.notna().sum():,} Reihen. Die Latte gilt für die beste von N "
               "Strategien; einzelne Werte darüber sind ein Hinweis, kein Beleg."
               .replace(",", "."))
    st.subheader("Die 20 höchsten Sharpe-Werte")
    top = reg.nlargest(20, "sharpe_tag")[["varianten_id", "markt", "zeitraum_start",
                                          "zeitraum_ende", "trades", "expectancy_netto_r",
                                          "sharpe_tag", "latte_heute", "ueber_latte",
                                          "parameter"]]
    st.dataframe(lesen.parameter_spalten(top), hide_index=True, width="stretch")

    st.subheader("Alle Versuche")
    filt = st.selectbox("Test", ["alle"] + sorted(VERSUCHE.test_id.unique()))
    d = VERSUCHE if filt == "alle" else VERSUCHE[VERSUCHE.test_id == filt]
    st.dataframe(d.drop(columns=["git_commit"], errors="ignore"), hide_index=True,
                 width="stretch")


# ----------------------------------------------------------------------------- Kandidaten
EIGENE = "Eigene Auswahl"
GRUEN, ROT = (0, 163, 108), (214, 69, 69)


def _heat(tab: pd.DataFrame, stellen: int = 1, spalten_summe: tuple[str, ...] = ()):
    """Styler: Zellen grün (positiv) oder rot (negativ), Stärke nach Betrag. Summen-Spalten
    werden getrennt skaliert und fett gesetzt."""
    werte = tab.drop(columns=list(spalten_summe), errors="ignore")
    grenze = float(np.nanmax(np.abs(werte.to_numpy()))) if werte.size else 1.0
    grenze_s = {c: float(np.nanmax(np.abs(tab[c].to_numpy()))) for c in spalten_summe}

    def farbe(v, g):
        if pd.isna(v) or not g:
            return ""
        a = min(abs(v) / g, 1.0) * 0.75 + 0.05
        r, gr, b = GRUEN if v > 0 else ROT
        return f"background-color: rgba({r},{gr},{b},{a:.2f}); color: #191919"

    st_ = tab.style.format(lambda v: "" if pd.isna(v) else _de(f"{v:+,.{stellen}f}"), na_rep="")
    st_ = st_.map(lambda v: farbe(v, grenze), subset=list(werte.columns))
    for c in spalten_summe:
        st_ = st_.map(lambda v, g=grenze_s[c]: farbe(v, g) + "; font-weight: 600", subset=[c])
    return st_


def _kachel(titel: str, wert: str, hilfe: str | None = None):
    """Kennzahl-Kachel; in einer waagrechten Reihe brechen sie am Handy auf zwei je Zeile um."""
    st.metric(titel, wert, help=hilfe, border=True, width=165)


def _richtung(anteil_long: float) -> str:
    return "nur Long" if anteil_long == 1 else ("nur Short" if anteil_long == 0
                                                 else "Long und Short")


def seite_kandidaten():
    st.title("Kandidaten und Portfolios")
    K = _kandidaten(str(ROOT))
    if K is None:
        st.info("Keine Kandidaten-Dateien in der Ablage (sessions/…/kandidaten_trades.json).")
        return
    start = K.forward_start
    tr_rs, ht_rs = K.rueckschau()
    letzter = ht_rs.datum.max()
    st.warning(
        f"**Rückschau, keine Prognose.** Die Kandidaten stammen aus Session 004: aus über "
        f"100.000 getesteten Varianten die, die 2019–2024 **und im Holdout 2025–2026** mindestens "
        f"+0,10 R je Trade hatten; davon die besten nach t-Wert, eine je Idee, Korrelation unter "
        f"0,5. Sie wurden also auch im Holdout ausgewählt. Alle Zahlen bis "
        f"{letzter:%d.%m.%Y} sind Rückschau und sehen deshalb gut aus. Ob ein Vorteil echt ist, "
        f"zeigt erst der Forward-Test"
        + (f" ab {start:%d.%m.%Y}" if start is not None else "") + " (unten).")

    js = kandidaten.je_strategie(tr_rs, ht_rs)
    strategien = [s for s in K.strategien if s in js.index]
    vordef = kandidaten.vordefinierte(K, js)
    forward_name = next(iter(vordef))

    # Auswahl: Liste und Häkchen halten sich gegenseitig auf Stand
    def _setze_haken():
        wahl = st.session_state["kp_portfolio"]
        if wahl in vordef:
            for s in strategien:
                st.session_state[f"kp_{s}"] = s in vordef[wahl]

    def _setze_liste():
        an = {s for s in strategien if st.session_state.get(f"kp_{s}")}
        st.session_state["kp_portfolio"] = next(
            (n for n, m in vordef.items() if set(m) == an), EIGENE)

    if "kp_portfolio" not in st.session_state:
        st.session_state["kp_portfolio"] = forward_name
        _setze_haken()
    for s in strategien:
        st.session_state.setdefault(f"kp_{s}", s in vordef[forward_name])

    # 1. Portfolio wählen ---------------------------------------------------------------
    st.header("1. Portfolio wählen")
    st.selectbox("Portfolio", list(vordef) + [EIGENE], key="kp_portfolio",
                 on_change=_setze_haken,
                 help="Häkchen bei den Kandidaten unten ändern die Auswahl; passt sie zu keinem "
                      "vordefinierten Portfolio, steht hier „Eigene Auswahl“.")
    gewaehlt = [s for s in strategien if st.session_state.get(f"kp_{s}")]
    name = st.session_state["kp_portfolio"]
    st.caption("Nur „Alle 10“ ist eingefroren und läuft im Forward-Test. Alle anderen Portfolios "
               "sind nachträgliche Gedankenspiele auf denselben Rückschau-Daten.")

    portfolios = dict(vordef)
    if name == EIGENE:
        portfolios[EIGENE] = gewaehlt
    zeilen = []
    for n, mitglieder in portfolios.items():
        if not mitglieder:
            continue
        kz = kandidaten.kennzahlen(tr_rs[tr_rs.strategie.isin(mitglieder)], ht_rs)
        zeilen.append({"Portfolio": ("▶ " if n == name else "") + n,
                       "Forward-Test": "ja" if n == forward_name and start is not None
                       else "nein",
                       "Strategien": kz["strategien"], "Trades/Jahr": _zahl(kz["trades_jahr"]),
                       "Ø R": _r(kz["exp_r"], 3), "R je Jahr": _r(kz["r_jahr"], 0),
                       "Sharpe": _n(kz["sharpe"]), "Größter Rückgang": _r(kz["max_rueckgang"]),
                       "Pos. Monate": _pz(kz["pos_monate"]),
                       "Schlechtester Monat": f"{_r(kz['schlechtester_monat_r'])} "
                                              f"({kz['schlechtester_monat']})"})
    st.dataframe(pd.DataFrame(zeilen).set_index("Portfolio"), width="stretch")
    st.caption(f"Rückschau {ht_rs.datum.min():%d.%m.%Y} bis {letzter:%d.%m.%Y}. Gleiches Risiko "
               "je Strategie (1 R je Trade), Tagesergebnis = Summe aller Trades des Tages. "
               "Sharpe aus den Tagesergebnissen aller Handelstage, aufs Jahr gerechnet. "
               "Häufig/selten und Long/Short werden aus den Trades bestimmt.")

    # 2. Die Kandidaten ----------------------------------------------------------------
    st.header(f"2. Die {len(strategien)} Kandidaten")
    st.caption("Häkchen setzt oder nimmt die Strategie ins Portfolio. Alle Intraday ohne "
               "Übernacht-Position; Stop als Anteil der durchschnittlichen Tagesspanne der "
               "letzten 14 Handelstage. Linie: kumulierte R 2019 bis "
               f"{letzter:%d.%m.%Y}, grau der Holdout.")
    kurven = kandidaten.kurven_je_strategie(tr_rs)
    for i, s in enumerate(strategien):
        if i % 2 == 0:                      # zeilenweise, damit die Reihenfolge am Handy stimmt
            spalten = st.columns(2)
        titel, regel = kandidaten.BESCHREIBUNG.get(
            s, (kandidaten.kurz(s), json.dumps((K.einfrierung or {}).get("glieder", {})
                                                .get(s, {}), ensure_ascii=False)))
        z = js.loc[s]
        with spalten[i % 2].container(border=True):
            st.checkbox(f"**{titel}**", key=f"kp_{s}", on_change=_setze_liste)
            st.caption(f"{s.split('|')[0]} · {z.markt} · {_richtung(z.anteil_long)}"
                       + (" · im Forward-Test" if s in K.eingefroren else ""))
            st.markdown(regel)
            st.markdown(f"**{_zahl(z.trades_jahr)}** Trades/Jahr · **{_r(z.exp_r, 2)}** Ø · "
                        f"**{_pz(z.trefferquote)}** Treffer · **{_r(z.summe_r, 0)}** gesamt")
            st.plotly_chart(grafik.sparkline(kurven[s], holdout_start=kandidaten.HOLDOUT_START),
                            width="stretch", config={"displayModeBar": False},
                            key=f"spark_{s}")

    # 3. Auswertung --------------------------------------------------------------------
    st.header(f"3. Auswertung: {name}")
    if not gewaehlt:
        st.info("Keine Strategie ausgewählt.")
    else:
        _auswertung(tr_rs[tr_rs.strategie.isin(gewaehlt)], ht_rs, name, forward_name)

    # 4. Forward-Test ------------------------------------------------------------------
    st.header("4. Forward-Test „Alle 10“")
    _forward(K)


def _auswertung(tr: pd.DataFrame, ht: pd.DataFrame, name: str, forward_name: str):
    kz = kandidaten.kennzahlen(tr, ht)
    t = kandidaten.tage(tr, ht)
    st.caption(f"{kz['strategien']} Strategien · {ht.datum.min():%d.%m.%Y} bis "
               f"{ht.datum.max():%d.%m.%Y} · Rückschau"
               + ("" if name == forward_name else " · nicht im Forward-Test"))
    with st.container(horizontal=True, gap="small"):
        _kachel("Summe", _r(kz["summe_r"], 0), f"{_zahl(kz['trades'])} Trades")
        _kachel("Ø je Trade", _r(kz["exp_r"], 3),
                f"Mit doppelten Kosten: {_r(kz['exp_doppelt'], 3)}")
        _kachel("Trefferquote", _pz(kz["trefferquote"]))
        _kachel("Trades je Jahr", _zahl(kz["trades_jahr"]), f"R je Jahr: {_r(kz['r_jahr'], 0)}")
        _kachel("Sharpe (jährlich)", _n(kz["sharpe"]),
                "Tages-Sharpe: Mittel / Standardabweichung der Tagesergebnisse × √252, alle Handelstage. "
                "Rückschau, durch die Auswahl geschönt.")
        _kachel("Größter Rückgang", _r(kz["max_rueckgang"]), "Vom bisherigen Hoch")
        _kachel("Positive Monate", _pz(kz["pos_monate"]),
                f"Längste Minus-Serie: {kz['minus_serie']} Monate")
        _kachel("Schwächster Monat", _r(kz["schlechtester_monat_r"]))
    st.caption(f"Schlechtester Monat: {kz['schlechtester_monat']} · Ø mit doppelten Kosten "
               f"{_r(kz['exp_doppelt'], 3)} · längste Minus-Serie {kz['minus_serie']} Monate")

    st.subheader("Kapitalkurve und Rückgang vom Hoch")
    st.plotly_chart(grafik.portfolio_kurve(t, kandidaten.HOLDOUT_START), width="stretch")
    st.caption("Oben die kumulierte Summe je Handelstag, unten der Abstand zum bisherigen Hoch. "
               "Grau: 2025–2026, der Holdout, der bei der Auswahl genutzt wurde.")

    st.subheader("Monat für Monat")
    st.dataframe(_heat(kandidaten.monatstabelle(t), 1, ("Jahr",)), width="stretch")
    st.caption("Summe R je Kalendermonat, rechts die Jahressumme.")

    st.subheader("Jahr für Jahr")
    jt = kandidaten.jahrestabelle(tr, t)
    st.dataframe(jt.set_index("Jahr").style.format({
        "Trades": _zahl, "Ø R": lambda v: _r(v, 3), "Treffer": _pz, "Summe R": lambda v: _r(v),
        "Sharpe": _n, "Rückgang": lambda v: _r(v), "Pos. Monate": _pz}), width="stretch")
    st.caption(f"Rückgang = größter Abstand zum Hoch innerhalb des Jahres. "
               f"{ht.datum.max():%Y} bis {ht.datum.max():%d.%m.}")

    st.subheader("Strategie × Jahr")
    st.dataframe(_heat(kandidaten.strategie_jahr(tr, t), 1, ("Gesamt",)), width="stretch")
    st.caption("Summe R je Strategie und Jahr, sortiert nach der Gesamtsumme.")

    links, rechts = st.columns(2)
    with links:
        st.subheader("Korrelation der Tagesergebnisse")
        if tr.strategie.nunique() > 1:
            m = kandidaten.korrelation(tr, ht)
            m.index = m.columns = [kandidaten.kurz(s).removesuffix(" NQ") for s in m.columns]
            st.plotly_chart(grafik.korrelation(m), width="stretch")
            st.caption("Pearson über alle Handelstage, 0 an Tagen ohne Trade "
                       "(0 = unabhängig, 1 = gleichlaufend). Ohne Zusatz: NQ.")
        else:
            st.caption("Erst ab zwei Strategien.")
    with rechts:
        st.subheader("Verteilung der Trade-Ergebnisse")
        st.plotly_chart(grafik.histogramm(
            tr.r_netto.clip(-2, 6), f"{_zahl(len(tr))} Trades", "R netto (unter −2 und über 6 "
            "am Rand gesammelt)", linie=float(tr.r_netto.mean()),
            linie_text=_de(f"Ø {tr.r_netto.mean():+.2f} R")), width="stretch")
        st.subheader("Ausstiegsgründe")
        a = kandidaten.ausstiege(tr)
        st.dataframe(a.style.format({"Trades": _zahl, "Anteil": _pz,
                                     "Ø R netto": lambda v: _r(v, 3)}),
                     hide_index=True, width="stretch")


def _forward(K):
    ein = K.einfrierung
    if not ein:
        st.info("Keine forward_einfrierung.json in der Ablage.")
        return
    f = kandidaten.forward_stand(K)
    band = kandidaten.band_tabelle(ein)
    st.caption(f"{ein.get('name', '')} · eingefroren, gewertet ab {K.forward_start:%d.%m.%Y} · "
               f"{ein.get('gewichtung', '')} · Prüfsumme der Einfrierung "
               f"`{str(ein.get('einfrierung_sha256', ''))[:12]}…`")
    if f["trades"] == 0:
        st.info(f"Noch keine Forward-Trades in den Daten (letzter Handelstag "
                f"{K.handelstage.datum.max():%d.%m.%Y}). Sobald kandidaten_trades.json Trades ab "
                f"dem {K.forward_start:%d.%m.%Y} enthält, erscheinen sie hier, getrennt von der "
                "Rückschau.")
    else:
        art = st.error if f["status"].startswith(("Abbruch", "Entscheidung: verworfen")) else \
            st.success if f["status"] == "Entscheidung: bestanden" else st.info
        art(f"**Stand:** {f['status']} · {f['trades']} von {f['entscheidung_bei']} Trades bis "
            f"zur Entscheidung")
        b = f["band"]
        with st.container(horizontal=True, gap="small"):
            _kachel("Forward-Trades", _zahl(f["trades"]),
                    f"Letzter Handelstag {f['letzter_tag']:%d.%m.%Y}")
            _kachel("Summe", _r(f["summe_r"]))
            _kachel("Ø je Trade", _r(f["exp_r"], 3),
                    f"Mit doppelten Kosten: {_r(f['exp_doppelt'], 3)}")
            _kachel("Erwartung", "–" if b is None else _r(b["p50"]),
                    "Erst ab 20 Trades" if b is None else
                    f"Median des Bands bei diesem Stand. Band 5–95 %: {_r(b['p05'])} bis "
                    f"{_r(b['p95'])}; "
                    f"Abbruchgrenze (1 %): {_r(b['p01'])}")
    verlauf = None
    if f["trades"]:
        verlauf = pd.DataFrame({"n": np.arange(1, f["trades"] + 1),
                                "summe_r": f["trades_df"].r_netto.cumsum().to_numpy()})
    if not band.empty:
        st.plotly_chart(grafik.forward_band(band, verlauf), width="stretch")
        e = kandidaten.band_bei(band, int(band.n.iloc[-1]))
        st.caption(f"Erwartungsband: Bootstrap der Rückschau-Trades ({_zahl(10000)} Läufe), Summe "
                   f"R nach n Forward-Trades. Entscheidung bei {int(band.n.iloc[-1])} Trades: "
                   f"bestanden ab {_r(e['p05'], 0)} und Ø mit doppelten Kosten über 0. Auch ein "
                   f"Portfolio ohne Vorteil bestünde mit "
                   f"{_pz(ein.get('bestehen_ohne_vorteil_bei_entscheidung'))} Wahrscheinlichkeit.")
    with st.expander("Abbruchregel und eingefrorene Parameter"):
        st.markdown(ein.get("regel", "").replace("\n  ", " "))
        st.json(ein.get("glieder", {}), expanded=False)
    if f["trades"]:
        with st.expander("Alle Forward-Trades"):
            st.dataframe(f["trades_df"].assign(datum=f["trades_df"].datum.dt.date),
                         hide_index=True, width="stretch")


nav = st.navigation([st.Page(seite_uebersicht, title="Übersicht", default=True),
                     st.Page(seite_sessions, title="Sessions", url_path="sessions"),
                     st.Page(seite_test, title="Test", url_path="test"),
                     st.Page(seite_screening, title="Screening", url_path="screening"),
                     st.Page(seite_register, title="Register", url_path="register"),
                     st.Page(seite_kandidaten, title="Kandidaten und Portfolios",
                             url_path="kandidaten")])
nav.run()
