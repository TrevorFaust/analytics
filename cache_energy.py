"""Download the EIA state energy files the energy page reads.

The three files are the 1960-2024 complete release: consumption in Btu,
energy indicators, and carbon dioxide from energy consumption.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "energy"
FILES = {
    "use_all_btu.csv": "https://www.eia.gov/state/seds/sep_use/total/csv/use_all_btu.csv",
    "energy_indicators.csv": "https://www.eia.gov/state/seds/sep_indicators/energy_indicators.csv",
    "co2_all.csv": "https://www.eia.gov/state/seds/sep_co2/notes/co2_all.csv",
}


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        target = DATA / name
        print(f"Downloading {name}")
        urllib.request.urlretrieve(url, target)
        print(f"  {target.stat().st_size:,} bytes")
    from energy import publish_energy

    publish_energy()


if __name__ == "__main__":
    main()
