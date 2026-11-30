"""Google Flow helper: opens Chrome on Flow with a saved login and feeds you one scene prompt at a time.

  python flow_browser_helper.py                 # active drama, current episode
  python flow_browser_helper.py --episode 2 --drama <id>

In the terminal:  Enter = next scene (copies its prompt)   r = copy again   b = back   q = quit
After you download a clip from Flow, press Enter: the newest .mp4 in Downloads is moved to clips/scene_XX.mp4.
The first run asks you to sign in to Google in the opened window; the login is kept in ./chrome_flow_profile.
The script never clicks Generate for you - you paste, attach the 3 listed images and generate yourself.
"""
import argparse
import json
import shutil
import sys
import time
import tkinter as tk
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from mdstudio.store import Drama  # noqa: E402

FLOW_URL = "https://labs.google/fx/tools/flow"
PROFILE = Path(__file__).resolve().parent / "chrome_flow_profile"
DOWNLOADS = Path.home() / "Downloads"


def newest_mp4(since):
    c = [p for p in DOWNLOADS.glob("*.mp4") if p.stat().st_mtime > since]
    return max(c, key=lambda p: p.stat().st_mtime) if c else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drama")
    ap.add_argument("--episode", type=int)
    ap.add_argument("--no-browser", action="store_true", help="only copy prompts, do not open Chrome")
    a = ap.parse_args()
    d = Drama.load(a.drama)
    n = a.episode or d.state().get("current_episode") or 1
    pack_path = d.ep_dir(n) / "flow_production_pack.json"
    if not pack_path.exists():
        raise SystemExit(f"No prompts for episode {n}. Run: python studio.py prompts {n}")
    scenes = json.loads(pack_path.read_text(encoding="utf-8"))["scenes"]

    root = tk.Tk()
    root.withdraw()

    def copy(text):
        root.clipboard_clear()
        root.clipboard_append(text)
        root.update()

    pw = ctx = None
    if not a.no_browser:
        from playwright.sync_api import sync_playwright
        pw = sync_playwright().start()
        try:
            ctx = pw.chromium.launch_persistent_context(str(PROFILE), channel="chrome", headless=False,
                                                        no_viewport=True, accept_downloads=True)
        except Exception:  # noqa: BLE001  (Chrome not installed -> bundled Chromium)
            ctx = pw.chromium.launch_persistent_context(str(PROFILE), headless=False, no_viewport=True)
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        page.goto(FLOW_URL)
        print("Flow opened. Sign in once if asked, create/open a project, choose 'Ingredients to Video', 9:16.")

    i, since = 0, time.time()
    try:
        while 0 <= i < len(scenes):
            sc = scenes[i]
            out = Path(sc["clip"])
            copy(sc["prompt"])
            print(f"\n=== SCENE {sc['scene']}/{len(scenes)}  ({sc['seconds']}s) - prompt COPIED to clipboard ===")
            print("Attach these reference images:")
            for r in sc["refs"]:
                print(f"   {'OK ' if Path(r).exists() else 'MISSING '} {r}")
            print(f"Then generate, download, and press Enter (saves as {out.name})"
                  + ("  [already have this clip]" if out.exists() else ""))
            k = input("[Enter]=next  r=copy again  b=back  q=quit > ").strip().lower()
            if k == "q":
                break
            if k == "r":
                continue
            if k == "b":
                i, since = max(0, i - 1), time.time()
                continue
            f = newest_mp4(since)
            if f and not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(f), out)
                print(f"   moved {f.name} -> {out}")
            elif not out.exists():
                print("   (no new download found - save the clip manually as " + str(out) + ")")
            i, since = i + 1, time.time()
    finally:
        if ctx:
            ctx.close()
        if pw:
            pw.stop()
        root.destroy()
    have = sum(Path(s["clip"]).exists() for s in scenes)
    print(f"\n{have}/{len(scenes)} clips ready. When all are there: python studio.py build {n} --from-flow --upload")


if __name__ == "__main__":
    main()
