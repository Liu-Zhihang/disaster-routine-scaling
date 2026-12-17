"""Extract 2015–19 ACS estimates and vintage-matched area for the manuscript counties."""

import argparse
import csv
import hashlib
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import requests

BASE = "https://www2.census.gov/programs-surveys/acs/summary_file/2019"
GAZ = "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2019_Gazetteer/2019_Gaz_tracts_national.zip"
LOOKUP = BASE + "/documentation/user_tools/ACS_5yr_Seq_Table_Number_Lookup.txt"
STATES = {
    "01": ("Alabama", "al"),
    "05": ("Arkansas", "ar"),
    "12": ("Florida", "fl"),
    "16": ("Idaho", "id"),
    "19": ("Iowa", "ia"),
    "21": ("Kentucky", "ky"),
    "22": ("Louisiana", "la"),
    "26": ("Michigan", "mi"),
    "28": ("Mississippi", "ms"),
    "34": ("NewJersey", "nj"),
    "36": ("NewYork", "ny"),
    "40": ("Oklahoma", "ok"),
    "41": ("Oregon", "or"),
    "45": ("SouthCarolina", "sc"),
    "48": ("Texas", "tx"),
    "49": ("Utah", "ut"),
    "51": ("Virginia", "va"),
    "54": ("WestVirginia", "wv"),
    "72": ("PuertoRico", "pr"),
}
FIELDS = {
    "B01001": [1, *range(20, 26), *range(44, 50)],
    "B08201": [1, 2],
    "B08301": [1, 21],
    "B19013": [1],
    "C24010": [1, 19, 30, 34, 55, 66, 70],
}
FEATURES = [
    "home_work",
    "service_trades_production",
    "age_65",
    "no_vehicle",
    "household_income",
    "density",
]
DESCRIPTIONS = {
    "home_work": "B08301_021E / B08301_001E, worked at home among workers aged 16 and over.",
    "service_trades_production": "Sum of C24010_019E, 030E, 034E, 055E, 066E and 070E / C24010_001E. Service; natural resources, construction and maintenance; production, transportation and material-moving occupations, among civilian employed people aged 16 and over.",
    "age_65": "Sum of B01001 lines 020–025 and 044–049 / B01001_001E (total residents).",
    "no_vehicle": "B08201_002E / B08201_001E (households with zero vehicles among all households).",
    "household_income": "B19013_001E, median household income in 2019 inflation-adjusted US dollars.",
    "density": "B01001_001E / (2019 Census Gazetteer ALAND / 1,000,000), residents per square kilometre of land.",
}


def download(url, cache):
    dest = cache / url.rsplit("/", 1)[1]
    if dest.exists():
        return dest
    partial = dest.with_suffix(dest.suffix + ".part")
    for i in range(6):
        try:
            with requests.get(url, stream=True, timeout=(12, 110)) as response:
                response.raise_for_status()
                with partial.open("wb") as fout:
                    for block in response.iter_content(256 * 1024):
                        fout.write(block)
            if dest.suffix == ".zip":
                with ZipFile(partial) as z:
                    if z.testzip() is not None:
                        raise ValueError("Incomplete archive")
            elif partial.stat().st_size < 10:
                raise ValueError("Empty data")
            partial.replace(dest)
            return dest
        except (OSError, ValueError, requests.RequestException) as exc:
            partial.unlink(missing_ok=True)
            if i == 5:
                raise
            time.sleep(1.2 * (i + 1))
    raise RuntimeError(url)


def metadata(path):
    entries = list(csv.DictReader(path.read_text(encoding="latin1").splitlines()))
    result = {}
    for t, lines in FIELDS.items():
        first = [r for r in entries if r["Table ID"] == t and r["Start Position"]]
        if len(first) != 1:
            raise ValueError(t)
        start = int(first[0]["Start Position"]) - 1
        seq = int(first[0]["Sequence Number"])
        for l in lines:
            result.setdefault(seq, []).append((f"{t}_{l:03d}E", start + l - 1))
    return result


def geography(path, counties):
    by_log = {}
    with path.open(encoding="latin1", newline="") as f:
        for row in csv.reader(f):
            if row[2:4] != ["140", "00"]:
                continue
            tract = row[9] + row[10] + row[13]
            if tract[:5] not in counties:
                continue
            if row[48] != "14000US" + tract or len(tract) != 11 or row[4] in by_log:
                raise ValueError(row[4])
            by_log[row[4]] = tract
    return by_log


def summarize_state(code, counties, seq, cache):
    state, abbr = STATES[code]
    path = f"{BASE}/data/5_year_seq_by_state/{state}/Tracts_Block_Groups_Only/"
    sources = [path + f"g20195{abbr}.csv"]
    geo = geography(download(sources[0], cache), counties)
    data = {tract: {} for tract in geo.values()}
    for sequence, columns in seq.items():
        name = f"20195{abbr}{sequence:04d}000"
        u = path + name + ".zip"
        sources.append(u)
        with ZipFile(download(u, cache)) as z, z.open("e" + name + ".txt") as bf:
            seen = set()
            for row in csv.reader(io.TextIOWrapper(bf, encoding="latin1", newline="")):
                if row[5] not in geo:
                    continue
                tract = geo[row[5]]
                if tract in seen:
                    raise ValueError((u, tract))
                seen.add(tract)
                for v, j in columns:
                    s = row[j].strip()
                    if s in {".", "", "**", "-", "N", "X"}:
                        data[tract][v] = np.nan
                    else:
                        x = float(s)
                        data[tract][v] = x if x >= 0 else np.nan
            if set(data) != seen:
                raise ValueError((u, len(seen), len(data)))
    return pd.DataFrame.from_dict(data, orient="index"), sources


def main(roster, cache, out):
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    count = set(pd.read_csv(roster, dtype={"county": str}).county)
    states = sorted({x[:2] for x in count})
    seq = metadata(download(LOOKUP, cache))
    parts = []
    urls = [LOOKUP, GAZ]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for frame, links in pool.map(lambda c: summarize_state(c, count, seq, cache), states):
            parts.append(frame)
            urls.extend(links)
    frame = pd.concat(parts)
    if not frame.index.is_unique:
        raise ValueError("Repeated GEOID")
    with ZipFile(download(GAZ, cache)) as z, z.open(z.namelist()[0]) as f:
        areas = pd.read_csv(
            f, sep="\t", encoding="latin1", dtype={"GEOID": str}, usecols=["GEOID", "ALAND"]
        ).set_index("GEOID")
    frame["land_m2"] = areas.ALAND.reindex(frame.index)

    def ratio(t, lines):
        cols = [f"{t}_{n:03d}E" for n in lines]
        denom = frame[f"{t}_001E"].where(lambda x: x > 0)
        return frame[cols].sum(axis=1, min_count=len(cols)) / denom

    frame["home_work"] = ratio("B08301", [21])
    frame["service_trades_production"] = ratio("C24010", [19, 30, 34, 55, 66, 70])
    frame["age_65"] = ratio("B01001", [*range(20, 26), *range(44, 50)])
    frame["no_vehicle"] = ratio("B08201", [2])
    frame["household_income"] = frame.B19013_001E
    frame["density"] = frame.B01001_001E / (frame.land_m2.where(frame.land_m2 > 0) / 1e6)
    for v in FEATURES[:4]:
        if not frame[v].dropna().between(0, 1).all():
            raise ValueError(v)
    frame = frame.sort_index().rename_axis("tract")
    frame.to_csv(
        out / "acs_2019_manuscript_counties.csv.gz",
        compression={"method": "gzip", "mtime": 0},
        float_format="%.12g",
    )
    receipts = []
    for url in sorted(set(urls)):
        p = cache / url.rsplit("/", 1)[-1]
        receipts.append(
            {
                "url": url,
                "file": p.name,
                "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
        )
    pd.DataFrame(receipts).to_csv(out / "census_source_receipts.csv", index=False)
    (out / "acs_sources.json").write_text(
        json.dumps(
            {
                "release": "2015–2019 ACS five-year detailed estimates",
                "state_or_territory_count": len(states),
                "counties": len(count),
                "public_tract_rows": len(frame),
                "geography": "2010-vintage tract boundaries as of 2019; 11-digit GEOID; sequence geography summary level 140, component 00",
                "table_variables": DESCRIPTIONS,
                "estimate_handling": "Negative Census missing/suppression codes and nonpositive percentage denominators or land areas mapped to missing. No imputation.",
                "acs_documentation": "https://www.census.gov/programs-surveys/acs/data/summary-file/2019.html",
                "gazetteer": GAZ,
                "nonmissing_public_rows": frame[FEATURES].notna().sum().to_dict(),
            },
            indent=2,
        )
        + "\n"
    )
    print("Official ACS tract records", len(frame), "in", len(count), "counties", flush=True)


if __name__ == "__main__":

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roster", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    main(a.roster, a.cache, a.out)
