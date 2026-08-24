#!/usr/bin/env python3
"""Download the IBM Plex woff2 files so the dashboards render with no network.

    python src/fetch_fonts.py

Writes results/assets/fonts/*.woff2 and results/assets/fonts.css. If this is never run (or
there is no network), serve.py silently falls back to the system font stack — the pages still
work, they just look plainer.
"""
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "assets" / "fonts"
CSS_OUT = ROOT / "results" / "assets" / "fonts.css"

API = ("https://fonts.googleapis.com/css2"
       "?family=IBM+Plex+Mono:wght@400;500;600"
       "&family=IBM+Plex+Sans:wght@400;500;600;700"
       "&family=IBM+Plex+Serif:ital,wght@0,400;0,600;1,400"
       "&display=swap")
# a modern UA makes the API serve woff2 rather than legacy formats
UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/126.0 Safari/537.36")
KEEP = ("latin", "latin-ext")   # skip cyrillic/greek/vietnamese subsets


def get(url, timeout=45):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        css = get(API).decode("utf-8")
    except Exception as e:
        sys.exit(f"could not reach Google Fonts ({e}).\n"
                 "Not fatal — the dashboards fall back to system fonts.")

    blocks = re.findall(r"/\*\s*([\w-]+)\s*\*/\s*(@font-face\s*\{.*?\})", css, re.S)
    if not blocks:
        blocks = [("latin", b) for b in re.findall(r"(@font-face\s*\{.*?\})", css, re.S)]

    out_css, seen, n = [], set(), 0
    for subset, block in blocks:
        if subset not in KEEP:
            continue
        m = re.search(r"url\((https://fonts\.gstatic\.com/[^)]+\.woff2)\)", block)
        if not m:
            continue
        url = m.group(1)
        fam = (re.search(r"font-family:\s*'([^']+)'", block) or [None, "font"])[1]
        wt = (re.search(r"font-weight:\s*(\d+)", block) or [None, "400"])[1]
        sty = "italic" if "font-style: italic" in block else "normal"
        name = f"{fam.replace(' ', '')}-{wt}-{sty}-{subset}.woff2"
        if name not in seen:
            try:
                (OUT / name).write_bytes(get(url))
                seen.add(name); n += 1
                print(f"  {name}  ({(OUT / name).stat().st_size // 1024} KB)")
            except Exception as e:
                print(f"  skip {name}: {e}")
                continue
        out_css.append(re.sub(r"url\(https://[^)]+\.woff2\)", f"url(fonts/{name})", block))

    CSS_OUT.write_text("\n".join(out_css), encoding="utf-8")
    total = sum(f.stat().st_size for f in OUT.glob("*.woff2")) // 1024
    print(f"\n{n} files, {total} KB -> {OUT}")
    print(f"stylesheet -> {CSS_OUT}")
    print("\nserve.py will now use these instead of the Google Fonts CDN.")


if __name__ == "__main__":
    main()
