"""Cross-check OGLE-2026-BLG-0010 (+10-18d bump) against KMTNet 2026 Survey.

1. Fetches exact RA/Dec of OGLE-2026-BLG-0010 from OGLE-IV EWS
2. Matches it against the live KMTNet 2026 event table by sky coordinates
3. Fetches KMTNet light curve / event page to verify if the +10-18d bump is real
"""

from pathlib import Path
import re
from astropy.coordinates import SkyCoord
import astropy.units as u
import pandas as pd
import requests


OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_ogle_coord(event_slug: str = "2026/blg-0010") -> SkyCoord:
    url = f"https://ogle.astrouw.edu.pl/ogle4/ews/{event_slug}.html"
    html = requests.get(url, timeout=20).text
    # Look for RA/Dec like 17:52:12.34 -29:12:34.5
    m = re.search(r"(\d{2}:\d{2}:\d{2}\.\d+).*?([+-]\d{2}:\d{2}:\d{2}\.\d+)", html, re.S)
    if not m:
        raise ValueError(f"Could not parse RA/Dec from {url}")
    ra_s, dec_s = m.group(1), m.group(2)
    coord = SkyCoord(ra_s, dec_s, unit=(u.hourangle, u.deg), frame="icrs")
    print(f"[OGLE {event_slug}] RA={ra_s}, Dec={dec_s} -> ({coord.ra.deg:.5f}, {coord.dec.deg:.5f})")
    return coord


def find_kmtnet_match(target: SkyCoord) -> str | None:
    url = "https://kmtnet.kasi.re.kr/ulens/event/2026/"
    html = requests.get(url, timeout=25).text
    # Parse rows containing KMT-2026-BLG-XXXX and RA/Dec
    rows = re.findall(r"(KMT-2026-BLG-\d{4}).*?(\d{2}:\d{2}:\d{2}\.\d+).*?([+-]\d{2}:\d{2}:\d{2}\.\d+)", html, re.S)
    print(f"[KMTNet 2026] Parsed {len(rows)} events with coordinates.")
    best_id, best_sep = None, 9999.0
    for kmt_id, ra_s, dec_s in rows:
        try:
            c = SkyCoord(ra_s, dec_s, unit=(u.hourangle, u.deg), frame="icrs")
            sep = float(c.separation(target).arcsec)
            if sep < best_sep:
                best_sep = sep
                best_id = kmt_id
        except Exception:
            continue
    print(f"[KMTNet Match] Nearest: {best_id} at sep={best_sep:.2f}\"")
    return best_id if best_sep <= 5.0 else None


def inspect_kmtnet_event(kmt_id: str) -> None:
    url = f"https://kmtnet.kasi.re.kr/ulens/event/2026/view.php?event={kmt_id}"
    html = requests.get(url, timeout=20).text
    print(f"[KMTNet Page] {url} (len={len(html)})")
    # Print any data/photometry links or event notes
    links = re.findall(r'href=["\']([^"\']*(?:dat|pysis|lc|tar|gz|txt)[^"\']*)["\']', html, re.I)
    print("KMTNet data links:", links[:15])
    # Check for any classification / remark keywords
    notes = re.findall(r"(?:anomaly|binary|planet|clear|possible|status|t_0|t_E|u_0)[^<\n]{0,80}", html, re.I)
    for n in notes[:12]:
        print("  Note:", n.strip())


if __name__ == "__main__":
    c_ogle = get_ogle_coord("2026/blg-0010")
    kmt_match = find_kmtnet_match(c_ogle)
    if kmt_match:
        inspect_kmtnet_event(kmt_match)
    else:
        print("No KMTNet 2026 counterpart within 5 arcsec.")
