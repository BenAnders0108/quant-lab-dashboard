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


# ----------------------------------------------------------------------------- Kandidaten
HOLDOUT_GRAU = "#e4e4e4"
PORTFOLIO = "#257de0"
ROT = "#d64545"


def _holdout_band(fig: go.Figure, start, ende, zeile: int | None = None, text: bool = True):
    """Graue Fläche über dem Holdout, der bei der Auswahl genutzt wurde."""
    if ende is None or start is None or ende <= start:
        return
    kw = dict(x0=start, x1=ende, fillcolor=HOLDOUT_GRAU, opacity=0.7, line_width=0,
              layer="below")
    if zeile is not None:
        kw.update(row=zeile, col=1)
    if text:
        kw.update(annotation_text="Holdout, in der Auswahl genutzt",
                  annotation_position="top right", annotation_font_color=TEXT_2,
                  annotation_font_size=11)
    fig.add_vrect(**kw)


def portfolio_kurve(tage: pd.DataFrame, holdout_start, titel: str = "") -> go.Figure:
    """Kapitalkurve (oben) und Rückgang vom Hoch (unten). tage: datum, kum, rueckgang."""
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32],
                        vertical_spacing=0.06)
    ende = tage.datum.max() if len(tage) else None
    _holdout_band(fig, holdout_start, ende, zeile=1)
    _holdout_band(fig, holdout_start, ende, zeile=2, text=False)
    fig.add_trace(go.Scatter(x=tage.datum, y=tage.kum, mode="lines", name="Kapitalkurve",
                             line=dict(width=2, color=PORTFOLIO),
                             hovertemplate="%{x|%d.%m.%Y}<br>%{y:+.1f} R<extra></extra>"),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=tage.datum, y=tage.rueckgang, mode="lines", name="Rückgang",
                             line=dict(width=1.5, color=ROT), fill="tozeroy",
                             fillcolor="rgba(214,69,69,0.15)",
                             hovertemplate="%{x|%d.%m.%Y}<br>%{y:.1f} R vom Hoch<extra></extra>"),
                  row=2, col=1)
    _layout(fig, titel, hoehe=440)
    fig.update_yaxes(title="R kumuliert", row=1, col=1)
    fig.update_yaxes(title="Rückgang R", row=2, col=1)
    fig.update_layout(showlegend=False, hovermode="x unified")
    if len(tage):
        fig.update_xaxes(range=[tage.datum.min(), tage.datum.max()])
    return fig


def sparkline(kurve: pd.DataFrame, farbe: str = PORTFOLIO, holdout_start=None) -> go.Figure:
    """Kleine Kapitalkurve einer Strategie ohne Achsen. kurve: datum, kum."""
    fig = go.Figure()
    if holdout_start is not None and len(kurve):
        fig.add_vrect(x0=holdout_start, x1=kurve.datum.max(), fillcolor=HOLDOUT_GRAU,
                      opacity=0.7, line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=kurve.datum, y=kurve.kum, mode="lines",
                             line=dict(width=1.6, color=farbe),
                             hovertemplate="%{x|%d.%m.%Y}<br>%{y:+.1f} R<extra></extra>"))
    fig.update_layout(height=80, margin=dict(l=0, r=0, t=4, b=0), showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      hoverlabel=dict(bgcolor="white", font=dict(color=TEXT)))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, zeroline=True, zerolinecolor="#cfcfcf")
    return fig


def korrelation(matrix: pd.DataFrame, titel: str = "") -> go.Figure:
    """Korrelationsmatrix als Heatmap, Werte in den Zellen."""
    namen = list(matrix.columns)
    fig = go.Figure(go.Heatmap(
        z=matrix.to_numpy(), x=namen, y=namen, zmin=-1, zmax=1,
        colorscale=[[0, "#d64545"], [0.5, "#ffffff"], [1, "#257de0"]],
        text=matrix.to_numpy(), texttemplate="%{text:.2f}", textfont=dict(size=10),
        showscale=False, xgap=1, ygap=1,
        hovertemplate="%{y} / %{x}: %{z:.2f}<extra></extra>"))
    _layout(fig, titel, hoehe=120 + 34 * len(namen))
    fig.update_xaxes(tickangle=-45, side="bottom", showgrid=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, zeroline=False)
    return fig


def forward_band(band: pd.DataFrame, verlauf: pd.DataFrame | None,
                 abbruch_ab: int = 60) -> go.Figure:
    """Erwartungsband (p01/p05/p50/p95 der Summe R nach n Trades) und tatsächlicher Verlauf.
    verlauf: n, summe_r (kumuliert je Forward-Trade)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=band.n, y=band.p95, mode="lines", line=dict(width=0),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=band.n, y=band.p05, mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor="rgba(37,125,224,0.12)",
                             name="Band 5–95 %", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=band.n, y=band.p50, mode="lines", name="Erwartung (Median)",
                             line=dict(width=1.5, color=PORTFOLIO, dash="dot"),
                             hovertemplate="%{x} Trades: %{y:+.1f} R<extra>Median</extra>"))
    ab = band[band.n >= abbruch_ab]
    fig.add_trace(go.Scatter(x=ab.n, y=ab.p01, mode="lines", name="Abbruchgrenze (1 %)",
                             line=dict(width=1.5, color=ROT, dash="dash"),
                             hovertemplate="%{x} Trades: %{y:+.1f} R<extra>Abbruch</extra>"))
    if verlauf is not None and len(verlauf):
        fig.add_trace(go.Scatter(x=verlauf.n, y=verlauf.summe_r, mode="lines+markers",
                                 name="Forward-Test", line=dict(width=2.5, color=TEXT),
                                 marker=dict(size=4),
                                 hovertemplate="%{x} Trades: %{y:+.1f} R<extra>Forward</extra>"))
    _layout(fig, "", y="Summe R", x="Forward-Trades", hoehe=400)
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0),
                      margin=dict(l=8, r=8, t=12, b=40))
    return fig
