"""Upload a finished Short to YouTube Studio by driving the real Studio web page.

Why not the YouTube Data API? Uploads from an unaudited API project are locked to
private, and the default quota is ~6 uploads/day. Studio has neither problem.

You log in once in a dedicated Chrome profile (`python clipper.py --login`).
After that this module attaches to that Chrome over the DevTools port.
"""
import os
import shutil
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILE_DIR = os.path.join(HERE, ".chrome-profile")


class DailyLimit(Exception):
    pass


def _port_open(port: int) -> bool:
    """True only if a DevTools server (not just any program) answers on the port."""
    import urllib.request
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=1)
        return True
    except Exception:
        return False


def _chrome_exe() -> str:
    for p in (
        os.path.expandvars(r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%LocalAppData%\Google\Chrome\Application\chrome.exe"),
    ):
        if os.path.exists(p):
            return p
    found = shutil.which("chrome") or shutil.which("google-chrome")
    if not found:
        raise RuntimeError("Chrome not found")
    return found


def start_chrome(port: int, url: str = "https://studio.youtube.com"):
    """Start the dedicated Chrome (with DevTools port) if it is not already running."""
    if _port_open(port):
        return
    os.makedirs(PROFILE_DIR, exist_ok=True)
    subprocess.Popen([
        _chrome_exe(), f"--remote-debugging-port={port}", f"--user-data-dir={PROFILE_DIR}",
        "--no-first-run", "--no-default-browser-check", url,
    ])
    for _ in range(60):
        if _port_open(port):
            return
        time.sleep(0.5)
    raise RuntimeError("Chrome did not open the debug port")


def upload_short(video_path: str, title: str, description: str, port: int = 9333, timeout_min: int = 15,
                 visibility: str = "public") -> str:
    """Upload `video_path` as a Short (visibility: public | unlisted | private). Returns the share link (or '')."""
    from playwright.sync_api import sync_playwright

    start_chrome(port)
    with sync_playwright() as pw:
        browser = pw.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")
        ctx = browser.contexts[0]
        page = ctx.new_page()
        try:
            page.goto("https://studio.youtube.com", wait_until="domcontentloaded")
            page.wait_for_url("**/channel/**", timeout=60000)
            channel = page.url.split("/channel/")[1].split("/")[0].split("?")[0]
            page.goto(f"https://studio.youtube.com/channel/{channel}/videos/upload?d=ud", wait_until="domcontentloaded")
            page.wait_for_selector("input[type=file]", state="attached", timeout=60000)
            page.set_input_files("input[type=file]", video_path)

            title_box = page.locator("#title-textarea #textbox")
            title_box.wait_for(timeout=120000)
            page.wait_for_timeout(1500)
            for box, text in ((title_box, title[:100]), (page.locator("#description-textarea #textbox"), description)):
                box.click()
                page.keyboard.press("Control+A")
                page.keyboard.insert_text(text)
                page.wait_for_timeout(400)
            page.locator("[name=VIDEO_MADE_FOR_KIDS_NOT_MFK]").click()
            for _ in range(3):
                page.locator("#next-button").click()
                page.wait_for_timeout(1200)
            page.locator("[name=%s]" % {"public": "PUBLIC", "unlisted": "UNLISTED", "private": "PRIVATE"}[visibility]).click()

            done = page.locator("#done-button")
            deadline = time.time() + timeout_min * 60
            while time.time() < deadline:
                if "daily upload limit" in page.inner_text("body").lower():
                    raise DailyLimit("YouTube daily upload limit reached")
                if done.is_enabled():
                    break
                page.wait_for_timeout(1000)
            else:
                raise RuntimeError("upload did not finish in time")
            done.click()
            page.wait_for_function(
                "() => /Video published|Video processing|Uploaded/i.test(document.body.innerText)", timeout=90000)
            link = ""
            try:
                link = page.locator("a[href*='youtube.com/shorts'], a[href*='youtu.be']").first.get_attribute("href", timeout=3000) or ""
            except Exception:
                pass
            return link
        finally:
            page.close()
            browser.close()  # detaches only; the Chrome window stays open
