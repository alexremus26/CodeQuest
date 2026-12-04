"""Text Captcha: o întrebare scrisă deasupra unui câmp → citire cu Qwen-VL → răspuns cu LLM local → Check.

Întrebarea se citește din pixeli (crop deasupra câmpului de răspuns), nu din DOM.
Răspunsul îl dă Ollama qwen3:4b (temperatură 0) cu exemple few-shot din dataset-ul oficial.
"""
import csv
import random
import re
from functools import lru_cache
from pathlib import Path

from PIL import ImageOps

from core.types import CaptchaType, Detection, Grounder, SolveResult, Solver
from solvers.base import click_label

LLM_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
DATASET = Path("dataset/dataset")
FEWSHOT_FILES = [  # atenție: folderul de aritmetică are cratimă unicode (U+2010)
    DATASET / "commonsense reasoning" / "logical_qa_pairs.csv",
    DATASET / "text‐based arithmetic" / "math_captcha_data.csv",
]
READ_PROMPT = "Read the question written in this image. Output only the exact text, nothing else."
SYSTEM = (
    "You solve text CAPTCHA questions. Reply with ONLY the final answer: a single word, "
    "number or very short phrase. No explanation, no punctuation, no quotes."
)


@lru_cache(maxsize=1)
def _fewshot(k_per_file: int = 4) -> list[tuple[str, str]]:
    """Câteva perechi întrebare/răspuns scurte din dataset; seed fix ca promptul să fie stabil."""
    rng = random.Random(0)
    pairs = []
    for f in FEWSHOT_FILES:
        try:
            with f.open(encoding="utf-8") as fh:
                rows = [r for r in csv.DictReader(fh) if len(r["answer"].split()) <= 3]
        except (OSError, KeyError):
            continue  # dataset-ul lipsește → mergem fără exemple
        pairs += rng.sample(rows, min(k_per_file, len(rows)))
    return [(r["question"], r["answer"]) for r in pairs]


@lru_cache(maxsize=1)
def _llm():
    from langchain_ollama import ChatOllama

    return ChatOllama(model=LLM_MODEL, temperature=0, num_predict=24)


def answer(question: str) -> str:
    msgs = [("system", SYSTEM)]
    for q, a in _fewshot():
        msgs += [("human", q), ("ai", a)]
    msgs.append(("human", question))
    return normalize(_llm().invoke(msgs).content)


def normalize(text: str) -> str:
    """Prima linie, fără ghilimele/punctuație la capete: site-ul respinge 'Friday.' dar acceptă orice majuscule."""
    line = (text.strip().splitlines() or [""])[0]
    line = re.sub(r"^(answer|final answer)\s*:\s*", "", line, flags=re.I)
    return line.strip().strip("\"'`*.,;:!? ")


class TextSolver(Solver):
    type = CaptchaType.TEXT

    def __init__(self, grounder: Grounder):
        self.grounder = grounder

    def _locate(self, img, what: str):
        find = getattr(self.grounder, "locate_region", self.grounder.locate)
        boxes = find(img, what)
        return boxes[0] if boxes else None

    def read_question(self, img, field) -> str:
        # întrebarea stă imediat deasupra câmpului; o bandă lată prinde și întrebările lungi
        w = img.width
        band = (max(0, int(field.x1) - 300), max(0, int(field.y1) - 60),
                min(w, int(field.x2) + 300), int(field.y1) - 2)
        crop = ImageOps.expand(img.crop(band), border=40, fill="white")
        text = self.grounder.ask(crop, READ_PROMPT, max_tokens=64)
        return " ".join(text.split()).strip("\"'")

    def solve(self, browser, det: Detection) -> SolveResult:
        img = browser.screenshot()
        field = self._locate(img, "text input field with placeholder 'Enter answer here...'")
        if field is None:
            return SolveResult(success=False, steps=1, error="input field not found")
        question = self.read_question(img, field)
        if not question:
            return SolveResult(success=False, steps=2, error="empty question read")
        ans = answer(question)
        if not ans:
            return SolveResult(success=False, answer=question, steps=3, error="LLM: empty answer")

        browser.click(*field.center)
        browser.type(ans)
        if not click_label(browser, self.grounder, "Check"):
            return SolveResult(success=False, answer=ans, steps=5, error="'Check' button not found")
        browser.wait(1.5)
        return SolveResult(success=False, answer=f"{ans} (q: {question})", steps=5)  # verdictul îl dă verifier-ul
