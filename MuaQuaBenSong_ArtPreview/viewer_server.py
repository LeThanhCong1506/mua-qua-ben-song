"""Local asset catalogue and static viewer for Mua Qua Ben Song (Python 3)."""
import argparse
import json
import struct
import sys
import threading
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parent
DIRECTORIES = ("Characters", "Environment", "Costume", "Scenes")


def read_model(path):
    with path.open("rb") as stream:
        header = stream.read(20)
        magic, version, size, length, kind = struct.unpack("<4sIII4s", header)
        if magic != b"glTF" or version != 2 or kind != b"JSON" or length > size - 20:
            raise ValueError("Invalid GLB header")
        data = json.loads(stream.read(length))
    accessors = data.get("accessors", [])
    faces = 0
    for mesh in data.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if prim.get("mode", 4) == 4:
                acc = prim.get("indices", prim["attributes"].get("POSITION"))
                if acc is not None:
                    faces += accessors[acc]["count"] // 3
    return dict(path=path.relative_to(ROOT).as_posix(), name=path.stem,
                group=path.relative_to(ROOT).parts[0], tris=faces,
                clips=[a.get("name") for a in data.get("animations", [])],
                size=path.stat().st_size, skins=len(data.get("skins", [])))


def catalog():
    models = []
    for name in DIRECTORIES:
        for model in sorted((ROOT / name).rglob("*.glb")):
            try:
                models.append(read_model(model))
            except (ValueError, OSError, struct.error, IndexError, KeyError) as error:
                print(f"Skipped {model.name}: {error}", file=sys.stderr)
    return models


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript",
                      ".glb": "model/gltf-binary", ".mjs": "text/javascript"}

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in ("/catalog.json", "/media.json"):
            movie = "Preview/Mua_Qua_Ben_Song.mp4"
            data = catalog() if path == "/catalog.json" else {
                "movie": movie if (ROOT / movie).is_file() else None
            }
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        else:
            super().do_GET()


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--port", type=int, default=0)
    cli.add_argument("--no-browser", action="store_true")
    args = cli.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=str(ROOT))) as server:
        url = f"http://127.0.0.1:{server.server_port}/index.html"
        print(f"Thu vien 3D: {url}\nDung xem: nhan Ctrl+C hoac dong cua so nay.", flush=True)
        if not args.no_browser:
            threading.Timer(0.35, webbrowser.open, args=(url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
