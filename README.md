# Quant-Lab Dashboard

Zeigt die Ergebnisse des Quant-Labs an (Tests, Screening, Versuchs-Register). Es liest nur aus
der Ablage „Backtests / Quant-Lab“ in Google Drive und schreibt nichts. Regeln stehen allein im
Google Doc „00 Quant-Lab Regelwerk und Ablauf“; die Engine liegt im Repository `quant-lab`.

Keine Ergebnisdateien und keine Zugangsdaten in dieses Repository.

## Lokal starten

    pip install -r requirements.txt
    QUANTLAB_ABLAGE=/pfad/zur/ablage streamlit run app.py

`/pfad/zur/ablage` enthält `register/` und `sessions/` wie in Drive.

## Streamlit Community Cloud

Hauptdatei `app.py`. Unter *Advanced settings → Secrets*:

```toml
[drive]
register_id = "<Drive-Ordner-ID von register>"
sessions_id = "<Drive-Ordner-ID von sessions>"
dienstkonto = '''
{ ... Inhalt der JSON-Schlüsseldatei des Dienstkontos ... }
'''
```

Passwortschutz (nötig, wenn die App öffentlich ist):

```toml
[zugang]
passwort = "<langes, eigenes Passwort>"
```

Ohne richtiges Passwort lädt die App nichts aus Drive.

Das Dienstkonto bekommt in Drive nur Lesezugriff („Betrachter“) auf die Ordner `register` und
`sessions`, nicht auf `holdout`. Die Ablage wird alle 10 Minuten neu gelesen.

## Seite „Kandidaten und Portfolios“

Liest aus `sessions/<Session>/<Ordner>/` (heute `S004/holdout_und_forward_2026-12-13`):
`kandidaten_trades.json`, `kandidaten_handelstage.json`, `forward_einfrierung.json`. Gibt es
mehrere Ordner mit diesen Dateien, gilt der mit dem jüngsten Datum im Ordnernamen.

- Portfolios: gleiches Risiko je Strategie (1 R je Trade), Tagesergebnis = Summe der Trades des
  Tages, Tage ohne Trade zählen mit 0. Sharpe aus den Tagesergebnissen × √252.
- Alle Zahlen vor dem Start in `forward_einfrierung.json` sind Rückschau (die Kandidaten wurden
  im Holdout ausgewählt). Trades ab dem Start erscheinen nur im Abschnitt Forward-Test, mit
  Erwartungsband und Abbruchregel aus der Einfrierung. Neue Forward-Trades kommen als weitere
  Zeilen in `kandidaten_trades.json` (gleiches Format), die Handelstage in
  `kandidaten_handelstage.json`.
- Name und Regel in Worten je Strategie stehen in `dashboard/kandidaten.py` (`BESCHREIBUNG`).

## Tests

    python -m pytest -q
