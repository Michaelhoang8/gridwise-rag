"""Records the README demo video and screenshots against a running Gridwise (python -m gridwise.app).

    python scripts/record_demo.py http://127.0.0.1:8000 docs/media
"""

import asyncio
import sys
from pathlib import Path

from playwright.async_api import async_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/media")
W, H = 1600, 900


async def type_and_send(pg, text):
    await pg.click("#input")
    await pg.keyboard.type(text, delay=28)
    await pg.wait_for_timeout(300)
    await pg.click("#send")


async def until_idle(pg, timeout=240_000):
    await pg.wait_for_function("() => !document.querySelector('#send').disabled", timeout=timeout)
    await pg.wait_for_timeout(1200)


async def main():
    OUT.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        ctx = await b.new_context(viewport={"width": W, "height": H}, record_video_dir="/tmp/gw-video", record_video_size={"width": W, "height": H})
        pg = await ctx.new_page()
        await pg.request.post(f"{URL}/api/ops/reset")
        await pg.goto(URL)
        await pg.wait_for_timeout(1500)

        await type_and_send(pg, "What is the minimum approach distance for a qualified worker on 25 kV?")
        await until_idle(pg)
        await pg.screenshot(path=OUT / "ask.png")
        await pg.click(".cite >> nth=0")
        await pg.wait_for_timeout(1200)
        await pg.locator(".src.quar").scroll_into_view_if_needed()
        await pg.wait_for_timeout(1500)
        await pg.screenshot(path=OUT / "quarantine.png")

        await type_and_send(pg, "What's the dental plan coverage for crowns?")
        await until_idle(pg)
        await pg.screenshot(path=OUT / "refusal.png")

        await pg.click('.tab[data-v="agent"]')
        await pg.wait_for_timeout(800)
        await type_and_send(pg, "Create a high priority work order for TX-40712 to repair the oil leak.")
        await until_idle(pg, 400_000)
        await pg.screenshot(path=OUT / "agent.png")
        await pg.click(".wo .btn.go")
        await pg.wait_for_timeout(1500)
        await pg.screenshot(path=OUT / "agent-approved.png")

        await pg.click('.tab[data-v="evals"]')
        await pg.wait_for_timeout(2000)
        await pg.screenshot(path=OUT / "evals.png")
        await pg.mouse.move(800, 600)
        for _ in range(8):
            await pg.mouse.wheel(0, 260)
            await pg.wait_for_timeout(350)
        await pg.wait_for_timeout(800)

        await pg.click('.tab[data-v="lib"]')
        await pg.wait_for_timeout(1000)
        await pg.click("#doclist div:has-text('Community Bulletin')")
        await pg.wait_for_timeout(1500)
        await pg.screenshot(path=OUT / "library.png")
        await pg.wait_for_timeout(1500)
        await ctx.close()
        await b.close()


asyncio.run(main())
