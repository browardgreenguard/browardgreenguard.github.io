"""Download extra training photos from GBIF (gbif.org), beyond iNaturalist.

GBIF collects plant observations from many sources, including Pl@ntNet (phone
photos people take to identify plants) and naturalist groups worldwide. This
script skips iNaturalist (fetch_photos.py already covers it) and skips
herbarium specimens (dried, pressed plants look nothing like a live plant).
Only photos with a Creative Commons or public-domain license are used, and
every photo's credit goes to data/attributions.csv.

    python fetch_more_photos.py                    # up to 200 extra photos per species
    python fetch_more_photos.py --per-species 100
    python fetch_more_photos.py --only firebush beautyberry wedelia

Photos are saved as data/images/<species_id>/gbif_*.jpg, next to the
iNaturalist ones. Run train.py afterwards.
"""
import argparse
import csv
import io
import os
import time

import requests
from PIL import Image

import config

API = "https://api.gbif.org/v1"
HEADERS = {"User-Agent": "broward-plant-id/1.0 (student project; AlexNet plant classifier)"}
INATURALIST_DATASET = "50c9509d-22c7-4a22-a47d-8c48425ef4a7"  # iNaturalist research-grade on GBIF
LICENSES = ["CC0_1_0", "CC_BY_4_0", "CC_BY_NC_4_0"]
MAX_SIDE = 800  # shrink big originals so the folder stays small
ATTRIB_FIELDS = ["file", "species", "observation", "attribution", "license"]


def get(session, endpoint, **params):
    for attempt in range(6):
        try:
            r = session.get(f"{API}/{endpoint}", params=params, timeout=30)
        except (requests.ConnectionError, requests.Timeout):
            print(f"  connection dropped, retrying in {10 * (attempt + 1)} s...")
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(10 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    raise SystemExit("GBIF isn't responding. Check your internet and run the same command again; "
                     "photos already downloaded are kept.")


def taxon_key(session, scientific):
    # "Heptapleurum actinophyllum (Schefflera actinophylla)" -> try both names.
    for name in [n.strip(" )") for n in scientific.split("(")]:
        m = get(session, "species/match", name=name, kingdom="Plantae")
        if m.get("matchType") in ("EXACT", "FUZZY") and m.get("rank") in ("SPECIES", "SUBSPECIES", "VARIETY"):
            # Synonyms point to the accepted name, which is what observations are filed under.
            return m.get("acceptedUsageKey") or m.get("usageKey")
    raise SystemExit(f"GBIF doesn't know {scientific!r}. Fix the name in docs/species.json.")


def photos(session, key):
    """Yields (occurrence, media) pairs for live-plant photos with a usable license."""
    offset = 0
    while True:
        page = get(session, "occurrence/search", taxonKey=key, mediaType="StillImage",
                   basisOfRecord="HUMAN_OBSERVATION", license=LICENSES, limit=300, offset=offset)
        for occ in page["results"]:
            if occ.get("datasetKey") == INATURALIST_DATASET:
                continue
            for m in occ.get("media", []):
                if m.get("type") == "StillImage" and m.get("identifier"):
                    yield occ, m
                    break  # one photo per observation keeps the set varied
        if page.get("endOfRecords", True):
            return
        offset += 300


def save(session, url, path):
    try:
        r = session.get(url, timeout=30)
    except (requests.ConnectionError, requests.Timeout):
        return False
    if r.status_code != 200:
        return False
    try:
        img = Image.open(io.BytesIO(r.content)).convert("RGB")
    except Exception:  # not an image (some links point to web pages)
        return False
    if min(img.size) < 200:
        return False
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    img.save(path, quality=90)
    return True


def credit(occ, m):
    who = m.get("rightsHolder") or m.get("creator") or occ.get("recordedBy") or "unknown"
    return f"{who}, via {occ.get('publisher') or occ.get('datasetName') or 'GBIF'}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-species", type=int, default=200, help="extra GBIF photos per species")
    ap.add_argument("--only", nargs="+", help="species ids to fetch (default: all)")
    args = ap.parse_args()
    cfg = config.load()
    species = config.load_species(cfg)
    ids = args.only or list(species)
    bad = [i for i in ids if i not in species]
    if bad:
        raise SystemExit(f"Unknown species ids: {bad}")

    session = requests.Session()
    session.headers.update(HEADERS)
    root = config.path("data/images")
    attrib_path = config.path("data/attributions.csv")
    new_file = not os.path.exists(attrib_path)
    os.makedirs(root, exist_ok=True)
    # Line-buffered: every credit is on disk as soon as its photo is, even if the fetch is stopped.
    with open(attrib_path, "a", newline="", encoding="utf-8", buffering=1) as f:
        attrib = csv.DictWriter(f, fieldnames=ATTRIB_FIELDS)
        if new_file:
            attrib.writeheader()
        for sid in ids:
            folder = os.path.join(root, sid)
            os.makedirs(folder, exist_ok=True)
            have = len([x for x in os.listdir(folder) if x.startswith("gbif_")])
            key = taxon_key(session, species[sid]["scientific"])
            for occ, m in photos(session, key):
                if have >= args.per_species:
                    break
                name = f"gbif_{occ['key']}.jpg"
                path = os.path.join(folder, name)
                if os.path.exists(path) or not save(session, m["identifier"], path):
                    continue
                attrib.writerow({"file": f"{sid}/{name}", "species": sid,
                                 "observation": f"https://www.gbif.org/occurrence/{occ['key']}",
                                 "attribution": credit(occ, m), "license": m.get("license") or occ.get("license", "")})
                have += 1
            f.flush()
            total = len(os.listdir(folder))
            print(f"  {sid:26s} {have:4d} GBIF photos  ({total} photos in total)")
    print("Done. Credits are in data/attributions.csv. Next: python train.py")


if __name__ == "__main__":
    main()
