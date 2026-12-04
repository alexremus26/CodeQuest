"""Unelte web: agentul vede doar pixeli și acționează prin coordonate."""
from __future__ import annotations

import io
import random
import time

from PIL import Image
from playwright.sync_api import sync_playwright


class Browser:
    def __init__(self, headless: bool = False, width: int = 1280, height: int = 900):
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=headless)
        self._ctx = self._browser.new_context(
            viewport={"width": width, "height": height}, device_scale_factor=1
        )
        self.page = self._ctx.new_page()

    def screenshot(self) -> Image.Image:
        return Image.open(io.BytesIO(self.page.screenshot())).convert("RGB")

    def goto(self, url: str) -> None:
        self.page.goto(url, wait_until="domcontentloaded")
        self.wait(1.0)

    def back(self) -> None:
        self.page.go_back(wait_until="domcontentloaded")
        self.wait(1.0)

    @property
    def url(self) -> str:
        return self.page.url

    def click(self, x: float, y: float) -> None:
        self.page.mouse.move(x, y, steps=random.randint(8, 20))
        self.page.mouse.click(x, y, delay=random.randint(40, 120))

    def type(self, text: str) -> None:
        self.page.keyboard.type(text, delay=random.randint(50, 120))

    def press(self, key: str) -> None:
        self.page.keyboard.press(key)

    def drag(self, x1: float, y1: float, x2: float, y2: float, steps: int = 25) -> None:
        self.page.mouse.move(x1, y1)
        self.page.mouse.down()
        self.page.mouse.move(x2, y2, steps=steps)
        self.page.mouse.up()

    def scroll(self, dy: int) -> None:
        self.page.mouse.wheel(0, dy)
        self.wait(0.5)

    def wait(self, seconds: float) -> None:
        time.sleep(seconds)

    def close(self) -> None:
        self._ctx.close()
        self._browser.close()
        self._pw.stop()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
