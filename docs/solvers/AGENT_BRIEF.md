# Brief comun pentru solvere (citește tot înainte să scrii cod)

Proiect: agent care rezolvă CAPTCHA-uri pe `https://2captcha.com/demo/*` (hackathon Code Quest 2026).
Repo: `/Users/rosuae/Documents/CodeQuest`. Python: **`.venv/bin/python`** (3.12). Mac M4, 16GB RAM.

## Reguli din regulament (obligatorii)
- **Doar modele open-weights rulate local.** Niciun API cloud (OpenAI, Anthropic, Google etc.).
- **Fără hardcodare**: nicio valoare de răspuns scrisă în cod; răspunsul vine din ce vede agentul.
- **Acțiunile se fac pe pixeli, prin visual grounding**: coordonatele pentru click, drag sau type vin de la grounder (Qwen-VL) sau din analiza screenshot-ului. **Nu** `page.locator(...).click()`, **nu** `.fill()`, **nu** citit răspunsul din DOM. DOM-ul e permis doar în cod de test sau evaluare (ground truth), niciodată în solver.

## Reguli de lucru în paralel (alți 5 agenți lucrează simultan)
- Modifici **doar**: `solvers/<tip>.py`, `docs/solvers/<tip>.md` și, dacă îți trebuie un helper, fișiere **noi** cu prefixul tipului (ex. `perception/click_icons.py`). Scripturile de experiment le pui în `runs/scratch_<tip>/`, care nu intră în git.
- **Nu modifica** fișierele comune: `core/`, `agent/`, `browser/`, `grounding/`, `solvers/base.py`, `solvers/registry.py`, `scripts/`, `perception/` (cele existente). Dacă ai nevoie de o schimbare acolo, o descrii în documentul tău la „Schimbări cerute în cod comun”.
- **Nu face `git commit`/`push`/`checkout`/`stash`.** Integrarea o face coordonatorul.
- **GPU partajat:** orice script care încarcă Qwen-VL sau un model mare trebuie să ruleze în `with gpu_lock():` (`from scripts.gpu_lock import gpu_lock`). `scripts/try_solver.py` face asta automat. Nu ține lacătul mai mult de ~5 minute odată.
- Dependențe noi: doar dacă sunt mici și chiar necesare (`.venv/bin/pip install ...`); notează-le în document.

## Contractul solverului
```python
from core.types import CaptchaType, Detection, Grounder, SolveResult, Solver
from solvers.base import click_label, find

class TextSolver(Solver):
    type = CaptchaType.TEXT
    def __init__(self, grounder: Grounder): self.grounder = grounder
    def solve(self, browser, det: Detection) -> SolveResult:
        ...  # det.bbox poate fi None
        return SolveResult(success=False, answer=..., steps=n, error=None)  # verdictul final îl dă verifier-ul
```
Exemple complete: `solvers/normal.py` (OCR + type + Check) și `solvers/recaptcha_v3.py`.

## Unelte disponibile
- **Browser** (`browser/session.py`): `screenshot() -> PIL.Image` (1280×900, pixel = coordonată de click), `click(x, y)`, `type(text)`, `press(key)`, `drag(x1, y1, x2, y2, steps)`, `scroll(dy)`, `wait(s)`, `goto(url)`, `url`. Click-urile cu `page.mouse` funcționează și în iframe-uri (reCAPTCHA, MTCaptcha, Turnstile).
- **Grounder Qwen2.5-VL-3B** (`grounding/qwen_vl.py`, ~7s/apel):
  - `locate(img, "Check")` → `list[BBox]`; caută un **text exact** vizibil.
  - `locate_region(img, "text input field")` → `list[BBox]`; descriere liberă a unei zone.
  - `ask(img, prompt, max_tokens)` → `str`; întrebare liberă (citire text, descriere).
  - Merge pe crop-uri: `img.crop(box.as_tuple())`, iar coordonatele returnate sunt relative la crop, deci adaugi offset-ul. Crop-urile mici sunt mărite automat (zoom).
  - Lecții deja învățate: etichetele similare se confundă pe tot ecranul (crop pe zonă → corect); iconițele de ~15px nu le recunoaște; pentru OCR, **o margine albă de 40px** în jurul crop-ului a corectat o literă.
- **LLM text local**: Ollama `qwen3:4b-instruct-2507-q4_K_M` (`from langchain_ollama import ChatOllama` sau HTTP `localhost:11434`). ~1s pe răspuns scurt.
- **Modele echipă**: `from perception.ocr import OCR; OCR("weights/ocr.pt").read(crop)` (CRNN; bun pe stilul dataset, 0/5 pe stilul 2captcha Normal); `from perception.classifier import classify` (18 clase din dataset); YOLO (`weights/detector.pt`).
- **Dataset oficial** în `dataset/dataset/<clasă>/` (vezi `docs` din repo pentru formate), util ca date de antrenare.
- **Verificare** (`agent/verifier.py`): `check(browser)` → `True` dacă pagina arată „Captcha is passed successfully!”, `False` la eroare, `None` dacă nu apare niciun mesaj.

## Cum testezi
```bash
.venv/bin/python -m scripts.try_solver <tip> solvers.<tip>:<Clasa> --n 5          # headless
.venv/bin/python -m scripts.try_solver <tip> solvers.<tip>:<Clasa> --n 3 --show   # browser vizibil
```
Fiecare încercare reîncarcă pagina; vezi `runs/try_<tip>.jsonl` și `runs/debug/*.png` (fiecare apel Qwen cu box-ul desenat). Ca să inspectezi pagina, fă un screenshot și uită-te la el.

## Livrabile
1. `solvers/<tip>.py`: solverul, cu comentarii scurte doar pentru „de ce”.
2. `docs/solvers/<tip>.md`, cu secțiunile:
   - Cum arată CAPTCHA-ul (ce ai observat pe pagină)
   - Abordare (pașii, ce model la ce pas, de ce)
   - Rezultate (N încercări, câte PASS, timp mediu), din `try_solver`, nu estimate
   - Limitări și riscuri
   - Schimbări cerute în cod comun (dacă e cazul)
   - Linia de înregistrare: `register(XSolver(grounder))`
3. Raportul final (răspunsul tău): rata de PASS măsurată, fișierele create, ce nu merge.

## Buget
Țintă ~60–90 minute. Dacă te blochezi (de ex. anti-bot care nu lasă nimic să treacă), oprește-te, documentează ce ai încercat și raportează onest. O rată de PASS reală și mică e mai bună decât una inventată.
