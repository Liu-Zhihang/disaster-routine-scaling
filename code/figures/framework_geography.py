"""Prepare the deposited CONUS map inputs for Figure 1a."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import geopandas as gpd
import pandas as pd

CENSUS_BASE = "https://www2.census.gov/geo/tiger/GENZ2019/shp"
STATE_ARCHIVE = "cb_2019_us_state_20m.zip"
COUNTY_ARCHIVE = "cb_2019_us_county_5m.zip"
CONUS_ALBERS = 5070
EXCLUDED = {"02", "15", "60", "66", "69", "72", "78"}
HAZARD_GROUPS = {
    "tropical_cyclone": "tropical",
    "winter_storm": "winter",
    "severe_storm": "wind_fire",
    "wind_and_wildfire": "wind_fire",
    "flood": "urban_flood",
}
ROSTER = "data/results/continuous_118_20261203/amplitude_roster.csv"
TRACT_SUPPORT = "data/results/continuous_118_20261203/spatial_coverage.json"
EVENT_CATALOGUE = (
    "data/source_tables/people_place_figures_20261203/ed1_event_overview.csv"
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(project, cache, out):
    roster = pd.read_csv(project / ROSTER, dtype={"county": str})
    catalogue = pd.read_csv(project / EVENT_CATALOGUE)[["event", "hazard"]]
    catalogue = catalogue.rename(columns={"event": "physical_event"})
    support = json.loads((project / TRACT_SUPPORT).read_text())
    counties = gpd.read_file(cache / COUNTY_ARCHIVE)
    counties = counties.loc[counties.GEOID.isin(roster.county)].to_crs(CONUS_ALBERS)
    counties = counties.set_index("GEOID", verify_integrity=True).loc[
        sorted(roster.county.unique())
    ]
    centres = counties.geometry.representative_point()
    assert counties.geometry.covers(centres).all()
    locations = pd.DataFrame(
        {
            "county": counties.index,
            "county_name": counties.NAME,
            "state_fips": counties.STATEFP,
            "x_m": centres.x,
            "y_m": centres.y,
        }
    ).reset_index(drop=True)
    r = roster.merge(catalogue, on="physical_event", how="left", validate="many_to_one")
    r = r.merge(locations, on="county", how="left", validate="many_to_one")
    r["hazard_group"] = r.hazard.map(HAZARD_GROUPS)
    r["records"] = r.n0 + r.n1
    assert len(r) == support["registered_units"] == 118
    assert r.physical_event.nunique() == support["events"] == 18
    assert r.county.nunique() == support["census_counties"] == 103
    assert r.state_fips.nunique() == 16 and r.records.sum() == 975_092
    assert r.county.str[:2].eq(r.state_fips).all()
    assert r.hazard_group.notna().all() and r.x_m.notna().all()
    footprint = [
        "physical_event",
        "event",
        "county",
        "county_name",
        "state_fips",
        "hazard",
        "hazard_group",
        "records",
        "x_m",
        "y_m",
    ]

    states = gpd.read_file(cache / STATE_ARCHIVE)
    states = states.loc[
        ~states.STATEFP.isin(EXCLUDED), ["STATEFP", "STUSPS", "geometry"]
    ]
    states = states.sort_values("STATEFP").rename(
        columns={"STATEFP": "state_fips", "STUSPS": "state"}
    )
    assert len(states) == 49 and set(r.state_fips) <= set(states.state_fips)
    out.mkdir(parents=True, exist_ok=True)
    r.sort_values(["physical_event", "county"])[footprint].to_csv(
        out / "county_event_map.csv", index=False, float_format="%.3f"
    )
    shapes = out / "conus_states_2019.geojson.gz"
    shapes.write_bytes(
        gzip.compress(states.to_crs(4326).to_json(drop_id=True).encode(), mtime=0)
    )
    sources = {
        "projection": "NAD83 / Conus Albers (EPSG:5070)",
        "county_positions": "Interior representative points of Census county polygons",
        "cohort": {
            "physical_events": int(r.physical_event.nunique()),
            "county_events": len(r),
            "counties": int(r.county.nunique()),
            "states": int(r.state_fips.nunique()),
            "census_tracts": support["unique_tracts"],
            "device_event_records": int(r.records.sum()),
        },
        "inputs": {
            n: sha256(project / n) for n in (ROSTER, TRACT_SUPPORT, EVENT_CATALOGUE)
        },
        "census_archives": {
            n: {"url": f"{CENSUS_BASE}/{n}", "sha256": sha256(cache / n)}
            for n in (STATE_ARCHIVE, COUNTY_ARCHIVE)
        },
        "render_inputs": {
            n: sha256(out / n) for n in (shapes.name, "county_event_map.csv")
        },
    }
    (out / "map_sources.json").write_text(json.dumps(sources, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument(
        "--cache",
        type=Path,
        required=True,
        help="Directory holding the two Census archives",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    target = (
        args.out or args.project / "data/source_tables/framework_fig1_20261206"
    )
    prepare(args.project, args.cache, target)
