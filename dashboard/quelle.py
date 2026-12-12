"""Datenquelle des Dashboards: die Quant-Lab-Ablage.

Zwei Wege zur selben Ordnerstruktur (Regelwerk Kapitel 13):
- lokal: ein Ordner mit register/ und sessions/ (Tests, Entwicklung)
- drive: der Drive-Ordner „Backtests / Quant-Lab“, gelesen über ein Dienstkonto mit Lesezugriff;
  die Dateien werden in einen lokalen Zwischenspeicher gespiegelt.

Das Dashboard liest nur. Es schreibt nie nach Drive.
"""
from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path

ORDNER_MIME = "application/vnd.google-apps.folder"
NUR_DIESE = {"register", "sessions"}        # holdout/ bleibt draußen


def lokaler_ordner(pfad: str) -> Path:
    p = Path(pfad)
    if not (p / "register").is_dir():
        raise FileNotFoundError(f"Kein register/-Ordner unter {p}")
    return p


def drive_spiegeln(dienstkonto_info: dict, ordner: dict[str, str], ziel: str | None = None) -> Path:
    """Spiegelt die Drive-Ordner `ordner` (Name -> Ordner-ID, erlaubt: register, sessions) nach
    `ziel` (Standard: Temp-Ordner). Das Dienstkonto braucht nur Lesezugriff auf genau diese
    Ordner, nicht auf holdout/.
    Ungetestet ohne echtes Dienstkonto: nutzt nur files.list und files.get_media der Drive API v3.
    """
    unbekannt = set(ordner) - NUR_DIESE
    if unbekannt:
        raise ValueError(f"Nur {sorted(NUR_DIESE)} erlaubt, nicht {sorted(unbekannt)}")
    from google.oauth2 import service_account
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseDownload

    cred = service_account.Credentials.from_service_account_info(
        dienstkonto_info, scopes=["https://www.googleapis.com/auth/drive.readonly"])
    api = build("drive", "v3", credentials=cred, cache_discovery=False)
    ziel_pfad = Path(ziel or tempfile.mkdtemp(prefix="quantlab_"))

    def kinder(fid):
        token = None
        while True:
            r = api.files().list(q=f"'{fid}' in parents and trashed = false",
                                 fields="nextPageToken, files(id, name, mimeType, md5Checksum)",
                                 pageSize=1000, pageToken=token,
                                 supportsAllDrives=True, includeItemsFromAllDrives=True).execute()
            yield from r.get("files", [])
            token = r.get("nextPageToken")
            if not token:
                return

    def laden(fid, pfad: Path):
        pfad.parent.mkdir(parents=True, exist_ok=True)
        puffer = io.BytesIO()
        dl = MediaIoBaseDownload(puffer, api.files().get_media(fileId=fid))
        fertig = False
        while not fertig:
            _, fertig = dl.next_chunk()
        pfad.write_bytes(puffer.getvalue())

    def gehen(fid, pfad: Path):
        for f in kinder(fid):
            if f["mimeType"] == ORDNER_MIME:
                gehen(f["id"], pfad / f["name"])
            elif not f["mimeType"].startswith("application/vnd.google-apps"):
                laden(f["id"], pfad / f["name"])

    for name, fid in ordner.items():
        gehen(fid, ziel_pfad / name)
    return ziel_pfad


def aus_umgebung() -> Path:
    """Lokaler Ordner aus QUANTLAB_ABLAGE (für Entwicklung und Tests)."""
    return lokaler_ordner(os.environ.get("QUANTLAB_ABLAGE", "ablage"))
