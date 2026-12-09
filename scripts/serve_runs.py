"""Serve out/runs/ and monitor.html for watching a run, with HTTP Range so the page fetches only new log bytes.

    python scripts/serve_runs.py                       # http://127.0.0.1:8000/monitor.html?run=NAME
    python scripts/serve_runs.py --port 8000 --dir out/runs --bind 0.0.0.0     # reachable from other machines

Plain `python -m http.server` also works, but it ignores Range and sends whole files on every poll (gpu.jsonl grows to
~100 MB over a long run), so the page then polls big files less often. Standard library only.
"""
import argparse, functools, os, re
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

PAGE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "monitor.html"))


class Handler(SimpleHTTPRequestHandler):
    def translate_path(self, path):   # monitor.html comes from the repo unless the runs directory has its own copy
        p = super().translate_path(path)
        return PAGE if path.split("?", 1)[0] == "/monitor.html" and not os.path.exists(p) else p

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_head(self):
        m = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", "").strip())
        path = self.translate_path(self.path)
        if not m or not os.path.isfile(path):
            return super().send_head()
        size = os.path.getsize(path)
        start = int(m.group(1)); end = min(int(m.group(2)) if m.group(2) else size - 1, size - 1)
        if start >= size:
            self.send_response(416); self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0"); self.send_header("Last-Modified", self.date_time_string(os.path.getmtime(path)))
            self.end_headers(); return None
        f = open(path, "rb"); f.seek(start)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Last-Modified", self.date_time_string(os.path.getmtime(path)))
        self.end_headers()
        self._left = end - start + 1
        return f

    def copyfile(self, source, outputfile):
        left = getattr(self, "_left", None)
        if left is None: return super().copyfile(source, outputfile)
        while left > 0:
            buf = source.read(min(left, 1 << 16))
            if not buf: break
            outputfile.write(buf); left -= len(buf)
        self._left = None

    def log_message(self, *a): pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="out/runs"); ap.add_argument("--port", type=int, default=8000); ap.add_argument("--bind", default="127.0.0.1")
    a = ap.parse_args()
    srv = ThreadingHTTPServer((a.bind, a.port), functools.partial(Handler, directory=os.path.abspath(a.dir)))
    print(f"serving {os.path.abspath(a.dir)} on http://{a.bind}:{a.port}/monitor.html?run=NAME", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
