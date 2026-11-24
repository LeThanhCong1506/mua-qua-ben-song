"""Download the chosen Poly Haven ground scans and sky, checking the published hashes."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
HEADERS = {"User-Agent": "Mua Qua Ben Song environment study / Poly Haven asset import"}
GROUND = {"soil": "brown_mud", "grass": "forrest_ground_01", "mud": "mud_forest"}
MAPS = {"albedo": "Diffuse", "normal": "nor_gl", "roughness": "Rough", "height": "Displacement"}


def read_url(url):
    if urlsplit(url).hostname not in {"api.polyhaven.com", "dl.polyhaven.org"}:
        raise ValueError(f"Unexpected asset host: {url}")
    with urlopen(Request(url, headers=HEADERS), timeout=70) as response:
        return response.read()


def get_file(job):
    record, target = job
    checksum = record["md5"].lower()
    if target.is_file() and hashlib.md5(target.read_bytes()).hexdigest() == checksum:
        return
    data = read_url(record["url"])
    if len(data) != record["size"] or hashlib.md5(data).hexdigest() != checksum:
        raise ValueError(f"Checksum mismatch for {target.name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    partial.write_bytes(data)
    partial.replace(target)
    print(f"{target.relative_to(ROOT)} ({len(data):,} bytes)", flush=True)


def main():
    jobs = []
    for role, slug in GROUND.items():
        files = json.loads(read_url("https://api.polyhaven.com/files/" + slug))
        available = {key.lower(): key for key in files}
        for name, kind in MAPS.items():
            formats = files[available[kind.lower()]]["2k"]
            ext = "png" if name == "height" and "png" in formats else "jpg" if "jpg" in formats else "png"
            jobs.append((formats[ext], ROOT / "Textures" / "Ground" / role / f"{name}.{ext}"))
    sky = json.loads(read_url("https://api.polyhaven.com/files/farmland_overcast"))
    jobs.append((sky["hdri"]["2k"]["hdr"], ROOT / "Lighting" / "Troi_sau_mua.hdr"))
    dusk = json.loads(read_url("https://api.polyhaven.com/files/industrial_sunset_puresky"))
    jobs.append((dusk["hdri"]["4k"]["hdr"], ROOT / "Lighting" / "Chieu_sau_mua.hdr"))
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(get_file, jobs))


if __name__ == "__main__":
    main()
