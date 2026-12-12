"""Diagramme (Plotly) mit fester Farbzuordnung: Farbe folgt dem Markt bzw. der Gruppe, nie dem Rang.
Palette: Referenzpalette des dataviz-Verfahrens (Kategorie-Slots 1–3, Status grün/rot nur mit Text)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

TEXT = "#191919"
TEXT_2 = "#666666"
GITTER = "#e9e9e9"
NEUTRAL = "#b8b8b8"
MARKT_FARBE = {"NQ": "#257de0", "ES": "#f47230", "YM": "#00b894", "RTY": "#6a4ce2"}
GRUPPE = {"Treffer": "#f47230", "Vorfilter bestanden": "#257de0", "übrige": NEUTRAL}


def _layout(fig: go.Figure, titel: str = "", y: str = "", x: str = "", hoehe: int = 340):
    fig.update_layout(
        title=dict(text=titel, font=dict(size=15, color=TEXT), x=0, xanchor="left"),
        height=hoehe, margin=dict(l=8, r=8, t=44 if titel else 12, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT_2, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1,
                    font=dict(color=TEXT)),
        hoverlabel=dict(bgcolor="white", font=dict(color=TEXT)),
        barcornerradius=4, bargap=0.35, bargroupgap=0.08)
    fig.update_xaxes(title=x, showgrid=False, linecolor=GITTER, ticks="", zeroline=False)
    fig.update_yaxes(title=y, gridcolor=GITTER, zeroline=True, zerolinecolor="#cfcfcf",
                     zerolinewidth=1)
    return fig


def _ausgewiesen(fig: go.Figure, kurve: pd.DataFrame, gewertet_ab: int | None,
                 beschriften: bool = True):
    """Graue Fläche über Testjahren, die nur ausgewiesen, aber nicht gewertet werden."""
    if gewertet_ab is None or kurve.empty:
        return
    start = pd.to_datetime(kurve.handelstag).min()
    ende = pd.Timestamp(f"{gewertet_ab}-01-01")
    if start < ende:
        fig.add_vrect(x0=start, x1=ende, fillcolor="#efefef", opacity=0.6, line_width=0,
                      layer="below",
                      **(dict(annotation_text="nur ausgewiesen", annotation_position="top left",
                              annotation_font_color=TEXT_2) if beschriften else {}))


def kapitalkurve(kurve: pd.DataFrame, gewertet_ab: int | None = None) -> go.Figure:
    fig = go.Figure()
    _ausgewiesen(fig, kurve, gewertet_ab)
    for m, g in kurve.groupby("markt", sort=False):
        fig.add_trace(go.Scatter(x=pd.to_datetime(g.handelstag), y=g.r_kum_netto, name=m,
                                 mode="lines", line=dict(width=2, color=MARKT_FARBE.get(m)),
                                 hovertemplate="%{x|%d.%m.%Y}<br>%{y:.1f} R<extra>" + m +
                                 "</extra>"))
    _layout(fig, "Kapitalkurve der Testjahre (R netto, kumuliert)", y="R")
    fig.update_layout(hovermode="x unified", showlegend=kurve.markt.nunique() > 1)
    return fig


def drawdown(kurve: pd.DataFrame, gewertet_ab: int | None = None) -> go.Figure:
    fig = go.Figure()
    _ausgewiesen(fig, kurve, gewertet_ab, beschriften=False)
    for m, g in kurve.groupby("markt", sort=False):
        fig.add_trace(go.Scatter(x=pd.to_datetime(g.handelstag), y=g.drawdown_r, name=m,
                                 mode="lines", line=dict(width=2, color=MARKT_FARBE.get(m)),
                                 hovertemplate="%{x|%d.%m.%Y}<br>%{y:.1f} R<extra>" + m +
                                 "</extra>"))
    _layout(fig, "Drawdown (R)", y="R", hoehe=240)
    fig.update_layout(hovermode="x unified", showlegend=kurve.markt.nunique() > 1)
    return fig


def je_jahr(jahre: pd.DataFrame) -> go.Figure:
    """jahre: Spalten markt, jahr, r_summe, trades, gewertet (bool)."""
    fig = go.Figure()
    for m, g in jahre.groupby("markt", sort=False):
        farbe = MARKT_FARBE.get(m)
        fig.add_trace(go.Bar(
            x=g.jahr.astype(str), y=g.r_summe, name=m,
            marker=dict(color=[farbe if w else "rgba(0,0,0,0)" for w in g.gewertet],
                        line=dict(color=farbe, width=2)),
            customdata=g[["trades", "gewertet"]].assign(
                gewertet=g.gewertet.map({True: "gewertet", False: "nur ausgewiesen"})).values,
            hovertemplate="%{x}: %{y:.1f} R<br>%{customdata[0]} Trades · %{customdata[1]}"
                          "<extra>" + m + "</extra>"))
    _layout(fig, "Ergebnis je Testjahr (R netto)", y="R", hoehe=300)
    fig.update_layout(barmode="group", showlegend=jahre.markt.nunique() > 1)
    return fig


def screening_streuung(vf: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for gruppe in ("übrige", "Vorfilter bestanden", "Treffer"):
        g = vf[vf.gruppe == gruppe]
        if g.empty:
            continue
        gross = gruppe != "übrige"
        fig.add_trace(go.Scattergl(
            x=g.trades, y=g.expectancy_netto_r, mode="markers", name=gruppe,
            marker=dict(size=9 if gross else 5, color=GRUPPE[gruppe],
                        opacity=1 if gross else 0.45,
                        line=dict(color="white", width=2 if gross else 0)),
            customdata=g[["varianten_id", "markt", "untere_95_r"]].values,
            hovertemplate="%{customdata[0]} · %{customdata[1]}<br>%{x} Trades<br>"
                          "%{y:+.3f} R je Trade<br>untere 95-%-Grenze %{customdata[2]:+.3f}"
                          "<extra></extra>"))
    fig.add_hline(y=0.05, line=dict(color=TEXT_2, width=1, dash="dot"),
                  annotation_text="+0,05 R", annotation_font_color=TEXT_2)
    fig.add_vline(x=150, line=dict(color=TEXT_2, width=1, dash="dot"),
                  annotation_text="150 Trades", annotation_font_color=TEXT_2)
    _layout(fig, "Alle Kombinationen im Screening-Fenster", y="Netto-Expectancy je Trade (R)",
            x="Trades", hoehe=440)
    return fig


def zufalls_latte(kurven: dict[str, pd.DataFrame], aktuell: float | None) -> go.Figure:
    """kurven: Beschriftung -> DataFrame mit n, latte."""
    fig = go.Figure()
    farben = ["#257de0", "#f47230"]
    for (name, d), farbe in zip(kurven.items(), farben):
        fig.add_trace(go.Scatter(x=d.n, y=d.latte, name=name, mode="lines",
                                 line=dict(width=2, color=farbe),
                                 hovertemplate="N = %{x:,.0f}<br>Latte %{y:.2f} Sharpe/Jahr"
                                               "<extra>" + name + "</extra>"))
    if aktuell:
        fig.add_vline(x=aktuell, line=dict(color=TEXT_2, width=1, dash="dot"),
                      annotation_text=f"heute N = {aktuell:,.0f}".replace(",", "."),
                      annotation_font_color=TEXT_2)
    _layout(fig, "Zufalls-Latte der DSR je Zahl unabhängiger Versuche",
            y="Sharpe pro Jahr", x="Effektive Zahl der Versuche (log)", hoehe=340)
    fig.update_xaxes(type="log")
    return fig


def trichter(stufen: list[tuple[str, int]], titel: str) -> go.Figure:
    """Stufen von oben nach unten; eine Reihe, daher keine Legende, Werte direkt beschriftet."""
    namen = [s for s, _ in stufen][::-1]
    werte = [n for _, n in stufen][::-1]
    fig = go.Figure(go.Bar(x=werte, y=namen, orientation="h", marker=dict(color="#257de0"),
                           text=[f"{w:,}".replace(",", ".") for w in werte],
                           textposition="outside", textfont=dict(color=TEXT), cliponaxis=False,
                           hovertemplate="%{y}: %{x:,}<extra></extra>"))
    _layout(fig, titel, hoehe=60 + 44 * len(stufen))
    fig.update_xaxes(type="log", showgrid=False, showticklabels=False, title="")
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)", zeroline=False)
    fig.update_layout(showlegend=False, margin=dict(l=8, r=60, t=44, b=8))
    return fig


def histogramm(werte: pd.Series, titel: str, x: str, farbe: str = "#257de0",
               linie: float | None = None, linie_text: str = "", hoehe: int = 280) -> go.Figure:
    fig = go.Figure(go.Histogram(x=werte, nbinsx=40, marker=dict(color=farbe,
                                 line=dict(color="white", width=1)),
                                 hovertemplate="%{x}<br>%{y} Stück<extra></extra>"))
    if linie is not None:
        fig.add_vline(x=linie, line=dict(color=TEXT_2, width=1, dash="dot"),
                      annotation_text=linie_text, annotation_font_color=TEXT_2)
    _layout(fig, titel, y="Anzahl", x=x, hoehe=hoehe)
    fig.update_layout(showlegend=False, bargap=0.05)
    return fig
