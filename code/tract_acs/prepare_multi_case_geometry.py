"""Prepare 2019 Census geometry for verified public-facing atlas data."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path

import geopandas as gpd
import pandas as pd

from export_multi_case_atlas import (
    BOUNDARIES,
    CORRELATIONS,
    MAPS,
    PROVENANCE,
    SCREEN,
    read_csv,
    sha,
)
from prepare_acs import download

CRS = "EPSG:5070"
URL = "https://www2.census.gov/geo/tiger/GENZ2019/shp/cb_2019_{state}_tract_500k.zip"
DAILY_FILES = ("ed1_event_overview.csv", "ed1_event_daily.csv")


def verify_manifest(bundle, names):
    checksums = dict(
        (name, digest)
        for digest, name in (
            line.split("  ", 1)
            for line in (bundle / "SHA256SUMS").read_text().splitlines()
        )
    )
    for name in names:
        assert checksums[name] == sha(bundle / name), name


def prepare(bundle, cache, case_receipts, daily_sources):
    verify_manifest(bundle, (SCREEN, MAPS, CORRELATIONS, PROVENANCE))
    maps = read_csv(bundle / MAPS, usecols=["county", "tract"])
    counties = set(maps.county)
    states = sorted({county[:2] for county in counties})
    legacy = {
        r["state"]: r["sha256"] for r in json.loads(case_receipts.read_text())["files"]
    }
    cache.mkdir(parents=True, exist_ok=True)

    def load_state(state):
        url = URL.format(state=state)
        archive = download(url, cache)
        digest = sha(archive)
        if state in legacy:
            assert (
                digest == legacy[state]
            ), f"Unexpected vintage/source bytes for {state}"
        data = gpd.read_file(archive, columns=["GEOID", "ALAND"])
        data = data.loc[data.GEOID.str[:5].isin(counties)].rename(
            columns={"GEOID": "tract", "ALAND": "land_m2"}
        )
        assert not data.empty and data.tract.str.startswith(state).all()
        return data.to_crs(CRS), {
            "state_fips": state,
            "url": url,
            "sha256": digest,
            "bytes": archive.stat().st_size,
        }

    with ThreadPoolExecutor(max_workers=4) as workers:
        files = list(workers.map(load_state, states))
    frame = pd.concat([data for data, _ in files], ignore_index=True).sort_values(
        "tract"
    )
    assert (
        frame.tract.is_unique
        and frame.geometry.notna().all()
        and not frame.geometry.is_empty.any()
    )
    assert set(frame.tract.str[:5]) == counties
    assert set(maps.tract).issubset(set(frame.tract)), set(maps.tract) - set(
        frame.tract
    )
    assert frame.crs.to_epsg() == 5070

    provenance = json.loads((bundle / PROVENANCE).read_text())
    provenance["daily_source_sha256"] = {
        name: sha(daily_sources / name) for name in DAILY_FILES
    }
    provenance["geometry"] = {
        "product": "US Census Bureau 2019 1:500,000 cartographic boundaries for census tracts",
        "crs": CRS,
        "counties": len(counties),
        "tract_polygons": len(frame),
        "files": [receipt for _, receipt in files],
    }
    (bundle / BOUNDARIES).write_bytes(
        gzip.compress(frame.to_json(drop_id=True).encode("utf-8"), mtime=0)
    )
    (bundle / PROVENANCE).write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    (bundle / "SHA256SUMS").write_text(
        "".join(
            f"{sha(bundle / name)}  {name}\n"
            for name in sorted([SCREEN, MAPS, CORRELATIONS, BOUNDARIES, PROVENANCE])
        )
    )
    print(
        f"{len(frame):,} tract polygons in {len(counties)} counties ({len(states)} states)"
    )


if __name__ == "__main__":
    sources = Path(__file__).resolve().parents[2] / "data/source_tables"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--case-receipts", type=Path, required=True)
    parser.add_argument(
        "--daily-sources", type=Path, default=sources / "people_place_figures_20261203"
    )
    options = parser.parse_args()
    prepare(options.bundle, options.cache, options.case_receipts, options.daily_sources)
