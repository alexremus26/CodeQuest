# Brief: capabilități universale (o familie, orice site)

Refacem agentul ca să fie **modular și universal**: o capability per FAMILIE de provocare, nu per site.
Agentul universal (`agent/universal.py`) face: `detect() → Challenge → capability.solve() → verificare`.
Merge pe 2captcha, neal.fun și orice site nou, pentru că familiile sunt aceleași peste tot.

## Contractul (NU-l modifica — e fix)
`agent/capabilities.py`:
```python
class Family:
    TEXT, IMAGE_GRID, CHECKBOX, ROTATE, CLICK_ORDER, PASSIVE, UNKNOWN

@dataclass
class Challenge:
    family: str
    target: str | None       # ex. grilă: "stop sign" / "vegetable"
    region: BBox | None       # zona provocării (poate fi None → detecteaz-o singur din pixeli)
    submit_label: str | None  # "Check" / "Verify" / "Submit" (poate fi None → caută-l)
    conf: float
    extra: dict               # extra["instruction"] = textul instrucțiunii citit de Qwen

class Capability(ABC):
    family: str
    def solve(self, browser, grounder, ch: Challenge) -> SolveResult: ...
```
`SolveResult(success, answer, steps, duration, error)` din `core/types.py`. Succesul REAL îl decide
orchestratorul prin `verifier.advanced()` — tu doar execuți acțiunea și întorci un SolveResult informativ.

## Reguli (ca la solverele precedente)
- Doar modele locale open-weights; fără hardcodare; acțiuni DOAR prin pixeli/grounding, niciodată DOM în capability.
- Butonul de submit: caută-l cu grounding (`solvers.base.click_label(browser, grounder, "Check")`) —
  încearcă mai multe etichete dacă `ch.submit_label` e None: "Check", "Verify", "Submit".
- Fiecare capability trebuie să meargă **indiferent de layout-ul site-ului** (2captcha ȘI neal).
- Atingi DOAR fișierul tău `solvers/cap_<familie>.py` + `docs/solvers/cap_<familie>.md`. NU atinge
  `agent/*.py`, `perception/detect.py`, `core/`, alte `solvers/`. Fără commit.
- GPU partajat: testele grele în `with gpu_lock():` (`from scripts.gpu_lock import gpu_lock`).

## Cod existent de refolosit (mută logica, nu rescrie)
- text → `solvers/normal.py`, `solvers/mtcaptcha.py`, `solvers/web_agent.py::_do_wiggles` (OCR Qwen + CRNN + preprocesare albastru)
- image_grid → `solvers/recaptcha_v2.py`, `solvers/web_agent.py::_do_grid` + `neal_layout`, `perception/recaptcha_v2_{yolo,clip,layout}`
- checkbox → `solvers/turnstile.py`, `solvers/web_agent.py::_do_checkbox`
- passive → `solvers/recaptcha_v3.py`
- rotate → `solvers/rotate.py`, `perception/rotate_angle.py`
- click_order → `solvers/click.py`, `perception/click_icons.py`

## Cum testezi (2captcha e accesibil fără poartă; neal are poarta Cloudflare, nu-l poți testa)
Scrie un mini-script în `runs/scratch_<familie>/` care deschide pagina 2captcha relevantă și cheamă
`cap.solve(browser, grounder, Challenge(...))`, apoi verifică cu `agent.verifier.advanced`. Sub `gpu_lock`.
Exemple de pagini: text→/demo/normal, /demo/mtcaptcha; image_grid→/demo/recaptcha-v2 (după checkbox);
checkbox→/demo/cloudflare-turnstile, /demo/recaptcha-v2; passive→/demo/recaptcha-v3; rotate→/demo/rotatecaptcha;
click_order→/demo/clickcaptcha. Raportează rata măsurată, nu estimată.

## Livrabile
1. `solvers/cap_<familie>.py` cu clasa `<Familie>Capability(Capability)`, `family = Family.<X>`,
   constructor `__init__(self, grounder)`, metodă `solve(self, browser, grounder, ch)`.
2. `docs/solvers/cap_<familie>.md`: cum detectezi zona/ținta, pașii, ce model, rezultate măsurate, limitări.
3. Raport final: rata de PASS măsurată pe 2captcha, fișierele create, ce nu merge.
