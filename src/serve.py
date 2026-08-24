#!/usr/bin/env python3
"""Serve the NSL-KDD dashboards locally. Fully offline — no CDN, no internet.

    python src/serve.py            # http://127.0.0.1:8000
    python src/serve.py 8080       # choose a port
    python src/serve.py --no-open  # don't launch a browser

Routes
    /          index — pick a dashboard
    /simple    presentation summary
    /full      full detail
    /<file>    anything else in results/ (CSVs, logs, JSON)

The dashboard files are HTML *fragments* (no <!doctype>/<head>/<body>) because the artifact
host supplies that skeleton. This server supplies the same skeleton locally, so one file feeds
both and edits show on refresh — no restart, no cache.

Fonts: if results/assets/fonts.css exists (run src/fetch_fonts.py once), the CDN <link> tags are
stripped and the local @font-face rules injected instead. If not, the pages fall back to the
system font stack and still work — just plainer.
"""
import http.server
import re
import socketserver
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FONT_CSS = RESULTS / "assets" / "fonts.css"

PAGES = {
    "/simple": (RESULTS / "dashboard_simple.html", "Presentation summary"),
    "/full":   (RESULTS / "dashboard.html",        "Full detail"),
}

CDN_LINK = re.compile(
    r'<link[^>]*(?:fonts\.googleapis\.com|fonts\.gstatic\.com)[^>]*>\s*', re.I)

CHROME = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>*{box-sizing:border-box}html,body{margin:0;padding:0}img,svg{max-width:100%%}button,a{font:inherit}</style>
%(fonts)s
%(fragment)s
<div id="localbar">
  <a href="/" title="All dashboards">◂ index</a>
  <span id="lb-sep">·</span>
  <a href="%(other_href)s">%(other_label)s</a>
  <button id="themebtn" aria-label="Toggle colour theme" title="Toggle light / dark">◐</button>
</div>
<style>
#localbar{position:fixed;right:16px;bottom:16px;z-index:200;display:flex;align-items:center;
  gap:10px;padding:7px 9px 7px 14px;border-radius:999px;
  background:var(--surface,#fff);border:1px solid var(--border-strong,#c7ccd6);
  box-shadow:0 4px 18px rgba(0,0,0,.16);font-size:13px}
#localbar a{color:var(--ink-2,#4b5160);text-decoration:none;white-space:nowrap}
#localbar a:hover{color:var(--accent,#2a78d6)}
#lb-sep{color:var(--ink-3,#79808f)}
#themebtn{width:30px;height:30px;border-radius:50%%;cursor:pointer;font-size:15px;line-height:1;
  border:1px solid var(--border,#e1e4ea);background:var(--surface-2,#f3f4f7);
  color:var(--ink-2,#4b5160)}
#themebtn:hover{color:var(--accent,#2a78d6)}
@media print{#localbar{display:none}}
</style>
<script>
(function(){
  var r=document.documentElement,b=document.getElementById("themebtn");
  function paint(){var t=r.getAttribute("data-theme");
    b.textContent = t==="dark"?"\\u263E":t==="light"?"\\u2600":"\\u25D0";}
  try{var s=localStorage.getItem("dash-theme");if(s)r.setAttribute("data-theme",s);}catch(e){}
  paint();
  b.addEventListener("click",function(){
    var c=r.getAttribute("data-theme"),n=c==="dark"?"light":c==="light"?null:"dark";
    if(n){r.setAttribute("data-theme",n);try{localStorage.setItem("dash-theme",n)}catch(e){}}
    else{r.removeAttribute("data-theme");try{localStorage.removeItem("dash-theme")}catch(e){}}
    paint();});
})();
</script>
</head>
<body></body>
</html>
"""

INDEX = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NSL-KDD Cascade — dashboards</title>
%(fonts)s
<style>
:root{color-scheme:light;--bg:#fbfbfc;--surface:#fff;--surface-2:#f3f4f7;--border:#e1e4ea;
  --ink:#13161d;--ink-2:#4b5160;--ink-3:#79808f;--accent:#2a78d6;--good:#008300}
@media (prefers-color-scheme:dark){:root{--bg:#16171a;--surface:#1c1e23;--surface-2:#22252b;
  --border:#2e323a;--ink:#f1f3f6;--ink-2:#b4bac6;--ink-3:#828a98;--accent:#3987e5;--good:#3ba33b}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font-size:16px;line-height:1.55;
  font-family:"IBM Plex Sans",ui-sans-serif,system-ui,sans-serif}
.w{max-width:760px;margin:0 auto;padding:76px 28px 60px}
h1{font-size:32px;font-weight:700;letter-spacing:-.02em;margin:0 0 12px;line-height:1.15}
.sub{color:var(--ink-2);margin:0 0 34px;max-width:60ch}
.cards{display:grid;gap:14px}
a.card{display:block;text-decoration:none;color:inherit;background:var(--surface);
  border:1px solid var(--border);border-radius:12px;padding:22px 24px;transition:border-color .12s}
a.card:hover{border-color:var(--accent)}
a.card h2{margin:0 0 6px;font-size:19px;font-weight:600;color:var(--accent)}
a.card p{margin:0;color:var(--ink-2);font-size:14.5px}
.files{margin-top:34px;border-top:1px solid var(--border);padding-top:22px}
.files h3{font-size:12px;letter-spacing:.1em;text-transform:uppercase;color:var(--ink-3);
  margin:0 0 12px;font-weight:500;font-family:"IBM Plex Mono",monospace}
.files a{display:inline-block;font-family:"IBM Plex Mono",monospace;font-size:12.5px;
  color:var(--ink-2);text-decoration:none;background:var(--surface-2);border:1px solid var(--border);
  padding:4px 10px;border-radius:5px;margin:0 6px 6px 0}
.files a:hover{color:var(--accent)}
footer{margin-top:36px;font-size:12.5px;color:var(--ink-3);
  font-family:"IBM Plex Mono",monospace}
footer b{color:var(--good);font-weight:500}
</style></head><body><div class="w">
<h1>NSL-KDD Detection Cascade</h1>
<p class="sub">Random Forest → Isolation Forest → LLM, evaluated on the official KDDTest+ split.
Served locally — nothing on this page reaches the network.</p>
<div class="cards">
  <a class="card" href="/simple"><h2>Presentation summary →</h2>
    <p>The headline result, what each detector catches, the complementarity table, and four
    points worth defending. Two minutes to read.</p></a>
  <a class="card" href="/full"><h2>Full detail →</h2>
    <p>All nine arms, ROC space, threshold sweep, calibration, eleven findings, limitations
    and implementation notes.</p></a>
</div>
<div class="files"><h3>Data files</h3>%(files)s</div>
<footer>offline: <b>%(fontstate)s</b> · edit the HTML and refresh — no restart needed</footer>
</div></body></html>
"""


def font_block():
    """Local @font-face rules, or empty (system-font fallback)."""
    if not FONT_CSS.exists():
        return ""
    css = FONT_CSS.read_text(encoding="utf-8")
    css = css.replace("url(fonts/", "url(/assets/fonts/")
    return f"<style>\n{css}\n</style>"


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(RESULTS), **kw)

    def _send(self, body, ctype="text/html; charset=utf-8"):
        b = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/") or "/"

        if path in ("/", "/index.html"):
            names = ["arms_all.csv", "arms_ml.csv", "roc_vs_arms.csv", "dashboard_data.json",
                     "pilot_low.csv", "pilot_medium.csv", "eval_llm.log", "llm_run.log"]
            links = "".join(f'<a href="/{n}">{n}</a>' for n in names if (RESULTS / n).exists())
            self._send(INDEX % {"fonts": font_block(), "files": links or
                                '<span style="color:var(--ink-3)">none yet</span>',
                                "fontstate": "fonts vendored" if FONT_CSS.exists()
                                else "system fonts (run src/fetch_fonts.py)"})
            return

        if path in PAGES:
            page, _ = PAGES[path]
            if not page.exists():
                self.send_error(404, f"{page.name} not found")
                return
            frag = page.read_text(encoding="utf-8")
            local = font_block()
            if local:
                frag = CDN_LINK.sub("", frag)      # offline: drop every CDN font link
            other = "/full" if path == "/simple" else "/simple"
            self._send(CHROME % {"fonts": local, "fragment": frag,
                                 "other_href": other, "other_label": PAGES[other][1]})
            return

        super().do_GET()

    def log_message(self, fmt, *args):
        msg = fmt % args
        if ".woff2" not in msg:
            sys.stderr.write(f"  {msg}\n")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    port = int(args[0]) if args else 8000
    socketserver.TCPServer.allow_reuse_address = True
    for i in range(10):
        try:
            httpd = socketserver.TCPServer(("127.0.0.1", port + i), Handler)
            break
        except OSError:
            continue
    else:
        sys.exit(f"no free port in {port}-{port + 9}")

    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    print(f"\n  NSL-KDD dashboards  →  {url}")
    print(f"     /simple   presentation summary")
    print(f"     /full     full detail")
    print(f"  fonts: {'local (offline)' if FONT_CSS.exists() else 'system fallback'}")
    print("  Ctrl-C to stop\n")
    if "--no-open" not in sys.argv:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n  stopped")
        httpd.server_close()


if __name__ == "__main__":
    main()
