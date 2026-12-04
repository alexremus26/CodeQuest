"""Colectează screenshot-uri de pe 2captcha.com/demo cu etichete YOLO generate automat.

Eticheta (bbox-ul widget-ului) vine din DOM — DOAR la colectare. La inferență detectorul
vede numai pixeli. Variații: dimensiunea ferestrei, scroll, CAPTCHA nou la fiecare reîncărcare.
Pagini fără niciuna dintre cele 8 clase → imagini negative (fără etichetă).

    python -m training.collect_screenshots --n 40               # 40 / tip
    python -m training.collect_screenshots --n 5 --out data/tmp # test rapid

Ieșire (format Ultralytics):
    data/yolo_widgets/images/{train,val}/*.png
    data/yolo_widgets/labels/{train,val}/*.txt   # "cls cx cy w h" normalizate
    data/yolo_widgets/meta/*.json                # bbox-uri butoane/câmpuri → evaluare grounding
    data/yolo_widgets/data.yaml
"""
import argparse
import json
import random
import time
from pathlib import Path

from browser.session import Browser
from core.types import CaptchaType

BASE = "https://2captcha.com/demo/"
CLASSES = [t for t in CaptchaType if t != CaptchaType.UNKNOWN]

PAGES = {
    CaptchaType.NORMAL: "normal",
    CaptchaType.CLICK: "clickcaptcha",
    CaptchaType.ROTATE: "rotatecaptcha",
    CaptchaType.TEXT: "text",
    CaptchaType.TURNSTILE: "cloudflare-turnstile",
    CaptchaType.RECAPTCHA_V2: "recaptcha-v2",
    CaptchaType.RECAPTCHA_V3: "recaptcha-v3",
    CaptchaType.MTCAPTCHA: "mtcaptcha",
}
NEGATIVE_PAGES = ["", "geetest", "keycaptcha", "lemin", "solvemedia"]

WIDGET_SEL = "[class*='_captchaWidgetContainer_']"
FORM_SEL = "form[class*='_widgetForm_']"  # reCAPTCHA v3 nu are widget vizibil → formularul
VIEWPORTS = [(1280, 900), (1366, 768), (1440, 900), (1536, 864), (1024, 768), (1280, 720)]
SLOW = {CaptchaType.TURNSTILE, CaptchaType.RECAPTCHA_V2, CaptchaType.MTCAPTCHA}

# elemente interactive salvate pentru evaluarea grounding-ului
META_JS = """() => [...document.querySelectorAll('main button, main input, main a, aside a')]
  .map(e => { const r = e.getBoundingClientRect();
              return {tag: e.tagName, text: (e.innerText || e.placeholder || '').trim().slice(0, 60),
                      box: [r.left, r.top, r.right, r.bottom]}; })
  .filter(e => e.text && e.box[2] - e.box[0] > 2 && e.box[1] >= 0 && e.box[3] <= innerHeight)"""


def widget_box(page, t: CaptchaType):
    sel = FORM_SEL if t == CaptchaType.RECAPTCHA_V3 else WIDGET_SEL
    el = page.locator(sel).first
    el.wait_for(state="visible", timeout=15_000)
    return el.bounding_box()


def to_yolo(box, vw, vh):
    """bbox DOM (px) → YOLO normalizat, tăiat la viewport. None dacă e vizibil < 60%."""
    x1, y1 = max(0, box["x"]), max(0, box["y"])
    x2, y2 = min(vw, box["x"] + box["width"]), min(vh, box["y"] + box["height"])
    if x2 <= x1 or y2 <= y1 or (x2 - x1) * (y2 - y1) < 0.6 * box["width"] * box["height"]:
        return None
    return (x1 + x2) / 2 / vw, (y1 + y2) / 2 / vh, (x2 - x1) / vw, (y2 - y1) / vh


def collect(n: int, n_neg: int, out: Path, val_frac: float, headless: bool):
    for sub in ("images/train", "images/val", "labels/train", "labels/val", "meta"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    jobs = [(t, PAGES[t]) for t in CLASSES for _ in range(n)]
    jobs += [(None, random.choice(NEGATIVE_PAGES)) for _ in range(n_neg)]
    random.shuffle(jobs)
    stats = {t.value if t else "negative": 0 for t in CLASSES + [None]}

    with Browser(headless=headless) as b:
        for i, (t, slug) in enumerate(jobs):
            vw, vh = random.choice(VIEWPORTS)
            b.page.set_viewport_size({"width": vw, "height": vh})
            name = f"{t.value if t else 'neg'}_{int(time.time() * 1000)}"
            try:
                b.page.goto(BASE + slug, wait_until="domcontentloaded", timeout=30_000)
                if t is not None:
                    widget_box(b.page, t)  # așteaptă să apară
                    b.wait(3.0 if t in SLOW else 1.0)
                    # scroll aleator; widget-ul rămâne de obicei în ecran
                    b.page.evaluate(f"window.scrollTo(0, {random.randint(0, 220)})")
                    b.wait(0.4)
                    yolo = to_yolo(widget_box(b.page, t), vw, vh)
                    if yolo is None:
                        print(f"[{i+1}/{len(jobs)}] skip {name}: widget în afara ecranului")
                        continue
                    label = f"{CLASSES.index(t)} " + " ".join(f"{v:.6f}" for v in yolo) + "\n"
                else:
                    b.wait(1.5)
                    b.page.evaluate(f"window.scrollTo(0, {random.randint(0, 400)})")
                    b.wait(0.4)
                    label = ""  # imagine negativă
                split = "val" if random.random() < val_frac else "train"
                b.screenshot().save(out / f"images/{split}/{name}.png")
                (out / f"labels/{split}/{name}.txt").write_text(label)
                meta = {"type": t.value if t else None, "url": b.url, "viewport": [vw, vh],
                        "elements": b.page.evaluate(META_JS)}
                (out / f"meta/{name}.json").write_text(json.dumps(meta))
                stats[t.value if t else "negative"] += 1
                print(f"[{i+1}/{len(jobs)}] {split:5s} {name}")
            except Exception as e:  # o pagină lentă nu oprește colectarea
                print(f"[{i+1}/{len(jobs)}] FAIL {name}: {type(e).__name__}: {str(e)[:80]}")

    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\n"
        f"names:\n" + "".join(f"  {i}: {t.value}\n" for i, t in enumerate(CLASSES))
    )
    print("\nColectat:", json.dumps(stats, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="mostre per tip")
    ap.add_argument("--neg", type=int, default=None, help="imagini negative (implicit n)")
    ap.add_argument("--out", type=Path, default=Path("data/yolo_widgets"))
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--show", action="store_true", help="browser vizibil")
    a = ap.parse_args()
    collect(a.n, a.n if a.neg is None else a.neg, a.out, a.val, headless=not a.show)
