"""Use every page in a real browser, with the real model answering: python scripts/browser_check.py [http://127.0.0.1:8000]

With FILM=file.webp it also films itself, which is where the README's moving picture comes from.
"""

import io
import os
import sys

from playwright.sync_api import expect, sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
FILM = os.environ.get("FILM")
SLOW = 240_000


def main() -> None:
    frames: list[tuple[bytes, int]] = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
        wrong: list[str] = []
        page.on("pageerror", lambda e: wrong.append(str(e)))
        page.on("console", lambda m: wrong.append(m.text) if m.type == "error" else None)

        def snap(ms: int) -> None:
            if FILM:
                frames.append((page.screenshot(type="png"), ms))

        def ask(text: str) -> None:
            page.fill("#input", text)
            snap(900)
            page.click("#send")
            page.wait_for_timeout(500)
            snap(500)
            while page.locator("#send").is_disabled():
                page.wait_for_timeout(700)
                snap(260)

        page.request.post(f"{BASE}/api/ops/reset")
        page.goto(BASE)
        expect(page.locator("#model")).to_contain_text("Ready")
        snap(700)
        ask("What is the minimum approach distance for a qualified worker on 25 kV?")
        answer = page.locator("#thread-ask .msg").last
        expect(answer.locator(".ans")).to_contain_text("0.9", timeout=SLOW)
        expect(answer).to_contain_text("Somebody tried to trick it")
        expect(page.locator(".src.quar")).to_have_count(1)
        answer.locator(".cite").first.click()
        expect(page.locator(".src.hl")).to_have_count(1)
        page.wait_for_timeout(500)
        snap(2800)
        ask("What's the dental plan coverage for crowns?")
        expect(page.locator("#thread-ask .msg").last).to_contain_text("won’t guess", timeout=SLOW)
        snap(2200)

        page.click("text=Ask the control room")
        ask("Create a high priority work order for TX-40712 to repair the oil leak.")
        page.wait_for_timeout(400)
        snap(1800)
        page.click("text=Yes, send them", timeout=SLOW)
        expect(page.locator("#thread-agent .mark")).to_have_text("On their way")
        snap(2400)

        for width in (1440, 390):
            page.set_viewport_size({"width": width, "height": 900})
            for path in ("/#ask", "/#agent", "/#evals", "/#lib", "/nice-try"):
                page.goto("about:blank")
                page.goto(BASE + path)
                page.wait_for_timeout(900)
                assert page.evaluate("document.documentElement.scrollWidth") <= width, f"{path} is too wide at {width}"
                if width == 1440 and path == "/#evals":
                    snap(2600)
        assert not wrong, wrong
        browser.close()
    print("every page works")
    if FILM:
        from PIL import Image

        kept: list[Image.Image] = []
        times: list[int] = []
        last = None
        for raw, ms in frames:
            if raw == last:
                times[-1] += ms
                continue
            last = raw
            kept.append(Image.open(io.BytesIO(raw)).convert("RGB").resize((1008, 630), Image.LANCZOS))
            times.append(ms)
        kept[0].save(FILM, save_all=True, append_images=kept[1:], duration=times, loop=0, quality=76, method=5)
        print(len(kept), "frames,", os.path.getsize(FILM) // 1024, "KB")


if __name__ == "__main__":
    main()
