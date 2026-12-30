"""Makes backend/cities.tsv.gz from the GeoNames data (CC BY 4.0).

    pip download geonamescache==3.0.2 --no-deps
    npm pack cities.json@1.1.67     (names of regions: package/admin1.json)
    python tools/make-cities.py geonamescache-*.whl admin1.json

One city per line, the largest first: name, region, country code, locator
square, other names. Only the square is kept, not the position.
"""
import gzip
import json
import sys
import zipfile
from pathlib import Path

SMALLEST = 2_000  # inhabitants
OTHER_NAMES_FROM = 10_000


def locator(lat: float, lon: float) -> str:
    x, y = min(lon + 180, 359.999), min(lat + 90, 179.999)
    return f"{chr(65 + int(x // 20))}{chr(65 + int(y // 10))}{int(x % 20 // 2)}{int(y % 10)}"


def latin(name: str) -> bool:
    return 2 < len(name) < 40 and all(ord(c) < 0x250 or 0x1E00 <= ord(c) < 0x1F00 for c in name)


with zipfile.ZipFile(sys.argv[1]) as wheel:
    cities = json.loads(wheel.read("geonamescache/data/cities1000.json"))
regions = {r["code"]: r["name"] for r in json.loads(Path(sys.argv[2]).read_text("utf-8"))}
lines = []
for city in sorted(cities.values(), key=lambda c: -c["population"]):
    if city["population"] < SMALLEST:
        break
    other = []
    if city["population"] >= OTHER_NAMES_FROM:
        other = sorted({n.strip() for n in city["alternatenames"] if latin(n.strip())} - {city["name"]})
    region = regions.get(f"{city['countrycode']}.{city['admin1code']}", "")
    square = locator(float(city["latitude"]), float(city["longitude"]))
    lines.append("\t".join((city["name"], region, city["countrycode"], square, "|".join(other))))
target = Path(__file__).resolve().parents[1] / "backend" / "cities.tsv.gz"
target.write_bytes(gzip.compress("\n".join(lines).encode(), 9, mtime=0))
print(len(lines), "cities,", target.stat().st_size, "bytes")
