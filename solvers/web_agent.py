"""neal.fun „I'm Not a Robot” — joc cu niveluri succesive (site-ul de demo al organizatorilor).

Un nivel odată: citește ce cere (Qwen), rutează, acționează, apasă butonul, jocul avansează.
Totul din pixeli + modelele noastre; poarta Cloudflare o trece omul înainte (vezi scripts/run_neal.py).

Niveluri văzute: 1 Checkbox · 2 Stop Signs (grilă) · 3 Wiggles (text) · 4 Vegetables (grilă) · 5 Rotation (jigsaw).
Stare măsurată pe imagini reale: checkbox + grile (stop sign YOLO 0.97, vegetable CLIP 8/9) solide;
wiggles slab (font deformat, Qwen 3B); rotation = best-effort.
"""
import re
import time

import numpy as np

from core.types import BBox
from perception import recaptcha_v2_yolo as yolo
from perception.recaptcha_v2_clip import canonical, probs
from perception.recaptcha_v2_layout import Layout, _merge, _runs
from solvers.base import click_label, find


def neal_layout(img) -> Layout | None:
    """Grila neal (antet albastru-cornflower ~[102,148,218]) din pixeli. find_layout din v2
    e reglat pe albastrul Google #1a73e8, prea strict pentru neal — de aici un detector propriu."""
    a = np.asarray(img.convert("RGB")).astype(int)
    r, g, bl = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    blue = (bl > 150) & (bl - r > 60) & (bl - g > 30)  # „albăstrui”, prinde cornflower
    runs = [x for x in _merge(_runs(blue.sum(axis=1) > 150), gap=12) if x[1] - x[0] > 40]
    if not runs:
        return None
    y1, y2 = max(runs, key=lambda r: r[1] - r[0])
    xs = np.nonzero(blue[y1:y2].mean(axis=0) > 0.3)[0]
    if len(xs) == 0:
        return None
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    W = x2 - x1
    white = (a > 235).all(axis=2)
    gy1 = y2
    while gy1 < min(a.shape[0], y2 + 60) and white[gy1, x1:x2].mean() > 0.9:
        gy1 += 1
    gy2 = min(a.shape[0], gy1 + W)  # grilă pătrată, cât antetul
    grid = BBox(x1, gy1, x2, gy2)
    colwhite = white[gy1:gy2, x1:x2].mean(axis=0) > 0.97
    inner = [c for c in _runs(colwhite) if c[0] > 10 and c[1] < W - 10]
    n = 4 if len(inner) >= 3 else 3
    return Layout(BBox(x1, y1, x2, y2), grid, n, None)

READ_TOP = "Read all the text at the top of this challenge card, line by line. Output only the text."
GRID_RE = re.compile(r"with\s+(?:a\s+|an\s+)?(.+?)\s*$", re.I)
CLIP_THR = {3: 0.20, 4: 0.20}
YOLO_THR = 0.30
MASK_FRAC = 0.02


class WebAgent:
    def __init__(self, browser, grounder):
        self.b, self.g = browser, grounder

    def _read(self, img, prompt):
        return self.g.ask(img, prompt, max_tokens=60) if hasattr(self.g, "ask") else ""

    def _level_id(self, img) -> str:
        """Subtitlul „Level N: Nume” — îl folosim ca să verificăm dacă nivelul chiar s-a schimbat."""
        t = self._read(img.crop((0, 0, img.width, img.height // 4)), "Read the small subtitle line under the title (e.g. 'Level 2: Stop Signs'). Output only that line.")
        m = re.search(r"level\s*\d+", t.lower())
        return m.group(0) if m else t.strip().lower()[:30]

    def play(self, max_levels=8) -> list[str]:
        """Rezolvă niveluri la rând. Un nivel e „trecut” DOAR dacă subtitlul se schimbă după acțiune."""
        from pathlib import Path
        dbg = Path("runs/neal_dbg"); dbg.mkdir(parents=True, exist_ok=True)
        log = []
        for i in range(max_levels):
            self.b.wait(1.5)
            img = self.b.screenshot()
            img.save(dbg / f"{i:02d}_before.png")
            before_id = self._level_id(img)
            top = self._read(img.crop((0, 0, img.width, img.height // 3)), READ_TOP).lower()
            kind = self._route(top)
            print(f"  [{i}] {before_id} → {kind}  « {top[:55].strip()} »", flush=True)
            try:
                getattr(self, f"_do_{kind}")(img, top)
            except Exception as e:
                log.append(f"{before_id}/{kind}: EROARE {type(e).__name__}: {str(e)[:70]}")
                break
            self.b.wait(2.0)
            after = self.b.screenshot(); after.save(dbg / f"{i:02d}_after.png")
            advanced = self._level_id(after) != before_id
            log.append(f"{before_id}/{kind} {'✓ avansat' if advanced else '✗ blocat'}")
            print(f"       {'✓ a avansat' if advanced else '✗ BLOCAT (nivelul nu s-a schimbat)'}", flush=True)
            if not advanced:
                print(f"       vezi runs/neal_dbg/{i:02d}_before.png și _after.png", flush=True)
                break
        return log

    def _route(self, top: str) -> str:
        if "not a robot" in top or "checkbox" in top:
            return "checkbox"
        if "enter the text" in top or "wiggle" in top:
            return "wiggles"
        if "reassemble" in top or "rotat" in top:
            return "rotation"
        if "select all" in top or "squares with" in top:
            return "grid"
        return "unknown"

    # ---------- varianta agentică: screenshot → detecție → LLM alege tool ----------
    def detect(self) -> dict:
        """Un tool face screenshot și descrie provocarea cu Qwen-VL + clasificatorul (18+1 clase).
        Întoarce text, ca LLM-ul (text-only) să poată decide ce tool de rezolvare să cheme."""
        from perception.classifier import classify
        img = self.b.screenshot()
        instr = self._read(img.crop((0, 0, img.width, img.height // 3)), READ_TOP)
        L = neal_layout(img)
        region = img.crop(L.grid.as_tuple()) if L else img.crop(
            (img.width // 3, img.height // 4, 2 * img.width // 3, 3 * img.height // 4))
        c = classify(region)
        return {"instruction": " ".join(instr.split())[:120],
                "classifier": c["class_key"], "confidence": round(c["confidence"], 2),
                "grid": None if not L else L.n}

    def play_llm(self, max_steps=16) -> list[str]:
        """LLM-ul (Ollama) alege tool-ul la fiecare pas, pe baza detecției. Verificarea = nivelul s-a schimbat."""
        from pathlib import Path
        from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
        from langchain_core.tools import tool
        from langchain_ollama import ChatOllama
        from agent.llm_orchestrator import LLM_MODEL

        dbg = Path("runs/neal_dbg"); dbg.mkdir(parents=True, exist_ok=True)
        trace, self._n = [], 0

        def verified(fn):
            before = self._level_id(self.b.screenshot())
            fn()
            self.b.wait(2.0)
            after = self.b.screenshot(); self._n += 1
            after.save(dbg / f"{self._n:02d}_after.png")
            adv = self._level_id(after) != before
            trace.append(adv)
            return "advanced to next level" if adv else "level did NOT change (still stuck)"

        @tool
        def detect_challenge() -> str:
            """Screenshot the page and describe the current challenge: instruction text, classifier guess, grid size."""
            d = self.detect(); print(f"    🔎 {d}", flush=True)
            import json; return json.dumps(d)

        @tool
        def click_checkbox() -> str:
            """Click an 'I'm not a robot' style checkbox. Use when the challenge is a checkbox."""
            return verified(lambda: self._do_checkbox(self.b.screenshot(), ""))

        @tool
        def solve_image_grid(target: str) -> str:
            """Select all grid squares containing <target> (e.g. 'stop sign', 'vegetable') and click Verify."""
            return verified(lambda: self._do_grid(self.b.screenshot(), f"with a {target}"))

        @tool
        def solve_text_image() -> str:
            """Read distorted text from the image, type it and submit. Use for 'enter the text' challenges."""
            return verified(lambda: self._do_wiggles(self.b.screenshot(), ""))

        tools = {t.name: t for t in [detect_challenge, click_checkbox, solve_image_grid, solve_text_image]}
        llm = ChatOllama(model=LLM_MODEL, temperature=0, num_predict=256).bind_tools(list(tools.values()))
        sys = ("You solve a sequence of 'are you human' challenges. Loop: call detect_challenge, then pick ONE "
               "solver tool (click_checkbox / solve_image_grid / solve_text_image) based on the instruction and "
               "classifier. For a grid, pass the object from the instruction as target. After a tool says "
               "'advanced', call detect_challenge again for the next one. If it 'did NOT change' twice, stop. "
               "When no challenge remains, reply DONE.")
        msgs = [SystemMessage(sys), HumanMessage("Start. Solve as many challenges in a row as you can.")]
        for _ in range(max_steps):
            ai = llm.invoke(msgs); msgs.append(ai)
            if not ai.tool_calls:
                break
            for c in ai.tool_calls:
                try:
                    out = tools[c["name"]].invoke(c["args"])
                except Exception as e:
                    out = f"error: {type(e).__name__}: {str(e)[:120]}"
                print(f"    🔧 {c['name']}({c['args']}) → {out}", flush=True)
                msgs.append(ToolMessage(str(out), tool_call_id=c["id"]))
        return [f"pas {i+1}: {'avansat' if a else 'blocat'}" for i, a in enumerate(trace)]

    # --- nivel 1: checkbox ---
    def _do_checkbox(self, img, top) -> bool:
        box = find(self.b, self.g, "I'm not a robot")
        if not box:
            return False
        # pătratul e în stânga textului (Qwen nu vede bine iconițe mici)
        self.b.click(box.x1 - max(22, 1.3 * box.height), box.center[1])
        self.b.wait(2.0)
        return True

    # --- niveluri 2 & 4: grilă de imagini ---
    def _do_grid(self, img, top) -> bool:
        m = GRID_RE.search(top.replace("\n", " "))
        target = canonical(m.group(1)) if m else None
        if not target:  # ținta e pe ultimul rând bold
            for line in reversed(top.splitlines()):
                if (target := canonical(line.strip())):
                    break
        L = neal_layout(img)
        if not L or not target:
            return False
        cells = L.tiles()
        tiles = [img.crop(c.as_tuple()) for c in cells]
        if yolo.supports(target):
            if L.n >= 4:
                scores = yolo.grid_mask_fraction(img.crop(L.grid.as_tuple()), L.n, target)
                pos = [i for i, s in enumerate(scores) if s >= MASK_FRAC]
            else:
                scores = yolo.tile_scores(tiles, target)
                pos = [i for i, s in enumerate(scores) if s >= YOLO_THR]
        else:
            scores = probs(tiles, target)
            pos = [i for i, s in enumerate(scores) if s >= CLIP_THR.get(L.n, 0.2)]
        for i in pos:
            self.b.click(*cells[i].center)
            self.b.wait(0.3)
        click_label(self.b, self.g, "Verify")
        self.b.wait(2.0)
        return True

    # --- nivel 3: text distorsionat cu linii ---
    def _do_wiggles(self, img, top) -> bool:
        box = find(self.b, self.g, "the distorted text image") or find(self.b, self.g, "Answer")
        if not box:
            return False
        # zona imaginii e deasupra câmpului Answer
        crop = img.crop((int(box.x1), max(0, int(box.y1) - 220), int(box.x2), int(box.y1) - 10))
        a = np.asarray(crop.convert("RGB")).astype(int)
        # textul albastru: păstrează unde B domină R (scoate liniile roșii)
        from PIL import Image, ImageOps
        mask = ((a[:, :, 2] - a[:, :, 0] > 25) & (a[:, :, 2] > 80)).astype("uint8") * 255
        clean = ImageOps.expand(Image.fromarray(255 - mask).convert("RGB"), 40, "white")
        text = "".join(self._read(clean, "Read the text. Output only the letters/digits, uppercase.").split())
        if not text:
            return False
        fld = find(self.b, self.g, "Answer")
        if fld:
            self.b.click(*fld.center)
        self.b.type(text)
        click_label(self.b, self.g, "Submit")
        self.b.wait(2.0)
        return True

    # --- nivel 5: jigsaw cu rotație (best-effort) ---
    def _do_rotation(self, img, top) -> bool:
        print("    rotation: nivel neimplementat (jigsaw cu rotație per-piesă)", flush=True)
        return False

    def _do_unknown(self, img, top) -> bool:
        print("    nivel nerecunoscut — mă opresc", flush=True)
        return False
