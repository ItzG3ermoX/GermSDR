"""City search for the receiver's place on the map. Works without the internet,
so nobody learns what the admin types. Data: GeoNames, CC BY 4.0."""
from __future__ import annotations

import gzip
import unicodedata
from functools import lru_cache
from pathlib import Path

# Letters that do not come apart into a plain letter and an accent.
PLAIN = str.maketrans({"ł": "l", "đ": "d", "ø": "o", "ı": "i", "ß": "ss", "æ": "ae", "œ": "oe", "þ": "th", "ð": "d",
                       "-": " ", "'": "", "’": "", "‘": "", ".": ""})
LARGE = 5_000  # this many of the largest cities, down to about 100 000 people


def fold(text: str) -> str:
    """Plzeň, PLZEN and plzen are the same."""
    parts = unicodedata.normalize("NFKD", text.casefold().translate(PLAIN))
    return " ".join("".join(c for c in parts if not unicodedata.combining(c)).split())


@lru_cache(maxsize=1)
def _cities() -> list[tuple[str, str, tuple[str, str, str, str]]]:
    data = gzip.decompress(Path(__file__).with_name("cities.tsv.gz").read_bytes()).decode("utf-8")
    result = []
    for line in data.splitlines():
        name, region, country, square, other = line.split("\t")
        # One string "|praha|prag|" takes far less memory than a list of names.
        others = f"|{'|'.join(sorted({fold(n) for n in other.split('|')}))}|" if other else ""
        result.append((fold(name), others, (name, region, country, square)))
    return result


def search(text: str, limit: int = 8) -> list[dict[str, str]]:
    """The best matches, each kind with the largest city first."""
    wanted = fold(text).replace("|", "")
    known = _cities()  # also for an empty search: the page asks for that to have the list ready
    if len(wanted) < 2:
        return []
    whole, begins, elsewhere, other_begins = [], [], [], []
    for rank, (name, others, city) in enumerate(known):
        # Names in other languages include old and odd ones: trust them fully
        # only for large cities, so Wien is Vienna but not some village.
        if name == wanted or (rank < LARGE and f"|{wanted}|" in others):
            whole.append(city)
        elif name.startswith(wanted) or (name[:2] == wanted[:2] and rank < LARGE and f"|{wanted}" in others):
            begins.append(city)
        elif f" {wanted}" in name:
            elsewhere.append(city)
        elif f"|{wanted}" in others and (rank < LARGE or f"|{wanted}|" in others):
            other_begins.append(city)
    found = (whole + begins[:limit - 2] + other_begins[:2] + begins[limit - 2:] + elsewhere + other_begins[2:])[:limit]
    return [{"name": n, "region": r, "country": c, "locator": s} for n, r, c, s in found]
