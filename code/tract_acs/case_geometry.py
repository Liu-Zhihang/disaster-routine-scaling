"""Extract 2019 Census cartographic tract boundaries for the selected case counties."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
from prepare_acs import download


def main(cache, out):
    cases = json.loads((out / "case_definition.json").read_text())["selected"]
    frames = []
    source = []
    for state in sorted({c["county"][:2] for c in cases}):
        u = f"https://www2.census.gov/geo/tiger/GENZ2019/shp/cb_2019_{state}_tract_500k.zip"
        p = download(u, cache)
        d = gpd.read_file(p)
        keep = {c["county"] for c in cases if c["county"][:2] == state}
        d = d[d.GEOID.str[:5].isin(keep)][["GEOID", "ALAND", "geometry"]].rename(
            columns={"GEOID": "tract", "ALAND": "land_m2"}
        )
        frames.append(d)
        source.append(
            {
                "state": state,
                "url": u,
                "file": p.name,
                "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
        )
    world = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs).to_crs(4326)
    assert world.tract.is_unique and world.geometry.notna().all()
    for c in cases:
        d = pd.read_csv(out / (c["case"] + "_case_map.csv"), dtype={"tract": str})
        assert set(d.tract).issubset(set(world.tract)), (
            c["county"],
            set(d.tract) - set(world.tract),
        )
        c["official_cartographic_tracts"] = int(world.tract.str.startswith(c["county"]).sum())
    path = out / "case_boundaries_2019.geojson.gz"
    path.write_bytes(
        gzip.compress(world.sort_values("tract").to_json(drop_id=True).encode(), mtime=0)
    )
    (out / "case_geometry_sources.json").write_text(
        json.dumps(
            {
                "vintage": "2019",
                "product": "US Census Bureau 1:500,000 cartographic boundary files for census tracts",
                "crs": "EPSG:4326; map panels rendered in NAD83 / Conus Albers (EPSG:5070)",
                "files": source,
                "cases": cases,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    main(a.cache, a.out)
