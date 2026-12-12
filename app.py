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

from dashboard import grafik, lesen, quelle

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


TESTS = _tests(str(ROOT))
VERSUCHE = _versuche(str(ROOT))


def _zahl(x) -> str:
    return f"{x:,.0f}".replace(",", ".")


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


nav = st.navigation([st.Page(seite_uebersicht, title="Übersicht", default=True),
                     st.Page(seite_sessions, title="Sessions", url_path="sessions"),
                     st.Page(seite_test, title="Test", url_path="test"),
                     st.Page(seite_screening, title="Screening", url_path="screening"),
                     st.Page(seite_register, title="Register", url_path="register")])
nav.run()
