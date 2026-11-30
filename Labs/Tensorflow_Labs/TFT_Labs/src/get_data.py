"""Download the UCI Beijing PM2.5 dataset and write data/beijing_pm25.csv.

Hourly readings from the US Embassy in Beijing, 2010-01-01 to 2014-12-31
(43,824 rows). Columns: year, month, day, hour, pm2.5 (ug/m3, "NA" when
missing), DEWP (dew point, C), TEMP (C), PRES (hPa), cbwd (combined wind
direction: NE / NW / SE / cv = calm-variable), Iws (cumulated wind speed, m/s),
Is (cumulated hours of snow), Ir (cumulated hours of rain).

Usage: python src/get_data.py
"""
import io
import ssl
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/381/beijing+pm2+5+data.zip"
MEMBER = "PRSA_data_2010.1.1-2014.12.31.csv"
OUT = Path(__file__).resolve().parent.parent / "data" / "beijing_pm25.csv"


def main() -> None:
    try:  # python.org macOS builds ship without a CA bundle; certifi fixes that
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = ssl.create_default_context()
    with urllib.request.urlopen(URL, timeout=60, context=ctx) as resp:
        archive = zipfile.ZipFile(io.BytesIO(resp.read()))
    raw = archive.read(MEMBER).decode()
    lines = raw.strip().splitlines()
    assert lines[0] == "No,year,month,day,hour,pm2.5,DEWP,TEMP,PRES,cbwd,Iws,Is,Ir", lines[0]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    n_missing = sum(1 for ln in lines[1:] if ln.split(",")[5] == "NA")
    print(f"wrote {OUT} -> {len(lines) - 1} rows, {n_missing} missing pm2.5 values")


if __name__ == "__main__":
    main()
