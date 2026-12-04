# CAPTCHA Agent — Code Quest 2026

Un agent care vede pagina, recunoaște tipul de CAPTCHA și îl rezolvă cu modelul potrivit.
Totul rulează **local**, cu modele open-weights. Niciun API cloud.

Diagrama arhitecturii: [`docs/toolkit.html`](docs/toolkit.html) (o deschizi în browser).
Ghidul de prezentare: [`docs/PREZENTARE.md`](docs/PREZENTARE.md).

---

## 1. Ce îți trebuie

- **Mac cu Apple Silicon** (M1–M4), ~16 GB RAM. Qwen-VL rulează prin MLX, care e doar pentru Apple Silicon.
- **Python 3.12** (3.15 e prea nou pentru PyTorch).
- **Ollama**, de pe [ollama.com](https://ollama.com), pentru LLM-ul local.
- ~10 GB spațiu pentru modele.

## 2. Instalare (o singură dată)

```bash
cd CodeQuest
python3.12 -m venv .venv
source .venv/bin/activate

pip install -r requirements-agent.txt
python -m playwright install chromium

ollama pull qwen3:4b-instruct-2507-q4_K_M
```

### Modelele (`weights/`, nu sunt în git)

În `weights/` trebuie să existe:

| Fișier | Ce e | De unde |
|---|---|---|
| `qwen2.5-vl-3b-4bit/` | Qwen2.5-VL (visual grounding) | se descarcă, vezi mai jos |
| `detector.pt` | YOLO11n antrenat de noi | de la echipă / `python -m training.train_detector` |
| `classifier.pt`, `class_map.json`, `model_meta.json` | EfficientNet-B0 antrenat de noi | de la echipă |
| `ocr.pt`, `ocr_meta.json`, `ocr_chars.json` | CRNN OCR antrenat de noi | de la echipă |
| `recaptcha_v2_yolo11x-seg.pt` | YOLO-seg COCO | se descarcă singur la prima rulare |

Descărcarea Qwen-VL (~3 GB):
```bash
mkdir -p weights/qwen2.5-vl-3b-4bit && cd weights/qwen2.5-vl-3b-4bit
HF_HUB_DISABLE_XET=1 hf download mlx-community/Qwen2.5-VL-3B-Instruct-4bit --exclude "*.safetensors" --local-dir .
curl -L -C - -o model.safetensors https://huggingface.co/mlx-community/Qwen2.5-VL-3B-Instruct-4bit/resolve/main/model.safetensors
cd ../..
```
`curl` reia descărcarea dacă se întrerupe; descărcarea direct prin `hf` se blochează uneori la jumătate.

CLIP (`openai/clip-vit-large-patch14`, ~1,7 GB) se descarcă automat la prima rulare a lui Rotate sau a grilelor.

## 3. Rulare

Activează mediul și verifică că Ollama merge:
```bash
source .venv/bin/activate
ollama ps          # dacă dă eroare, deschide aplicația Ollama
```

### Pe orice site (agentul universal)
```bash
python -m scripts.solve https://2captcha.com/demo/
```
- Pe o **pagină index** (ca `2captcha.com/demo/`) deschide pe rând link-urile spre cele 8 tipuri și le rezolvă.
- Pe o **pagină cu o provocare** o rezolvă direct:
  ```bash
  python -m scripts.solve https://2captcha.com/demo/rotatecaptcha
  ```
- Pe un site cu **poartă anti-bot** (ex. Cloudflare), adaugă `--gate`: scriptul te lasă să treci tu poarta, apoi apeși Enter.
  ```bash
  python -m scripts.solve https://neal.fun/not-a-robot/ --gate --steps 15
  ```

### Pe 2captcha, cu agentul LLM (cel mai testat)
```bash
ORCH=llm KEEP_OPEN=1 python -m scripts.run_2captcha                 # toate 8 tipurile
ORCH=llm KEEP_OPEN=1 python -m scripts.run_2captcha normal rotate   # doar unele
```
Tipuri: `normal`, `text`, `rotate`, `click`, `turnstile`, `recaptcha_v2`, `recaptcha_v3`, `mtcaptcha`.

| Variabilă | Efect |
|---|---|
| `ORCH=llm` | un LLM local alege uneltele (fără ea: orchestrator fix în cod) |
| `KEEP_OPEN=1` | browserul rămâne deschis la final |
| `DEBUG=1` | salvează în `runs/debug/` fiecare apel Qwen, cu box-ul desenat |
| `HEADLESS=1` | fără fereastră |
| `GROUNDER=dom` | test rapid fără Qwen (doar pentru dezvoltare) |

### Un singur solver, de mai multe ori
```bash
python -m scripts.try_solver rotate solvers.rotate:RotateSolver --n 5
```

## 4. Ce să te aștepți

- Modelele se încarcă ~25 s la pornire.
- Un apel Qwen-VL durează ~7 s, deci un CAPTCHA ia 15–90 s.
- reCAPTCHA v2 e cel mai lent (3–5 min): Google cere multe grile la rând. E pus ultimul.
- Rezultatele sunt în `runs/attempts.jsonl`, deciziile agentului LLM în `runs/agent_trace.jsonl`.

Rezultate măsurate pe 2captcha: v3, Normal, Text, Rotate, Click, Turnstile **5/5**, MTCaptcha **4/5**, reCAPTCHA v2 **~3/5**.

## 5. Probleme frecvente

| Simptom | Soluție |
|---|---|
| „alt test folosește GPU-ul, aștept...” | rulează deja alt script care folosește GPU-ul; așteaptă sau oprește-l. Lacăt blocat: `rm -rf /tmp/codequest_gpu.lock` |
| Browserul rămâne alb la pornire | e normal ~25 s, cât se încarcă modelele |
| Agentul LLM nu face nimic | Ollama nu rulează sau lipsește modelul: `ollama pull qwen3:4b-instruct-2507-q4_K_M` |
| neal.fun rămâne pe „Performing security verification” | poartă Cloudflare reală: rulează cu `--gate` și treci-o tu |
| Memorie plină / foarte lent | închide aplicațiile grele; Qwen-VL + CLIP + Ollama ocupă ~7 GB |

## 6. Structura

```
agent/        orchestrare: universal.py (orice site), llm_orchestrator.py, verifier.py, capabilities.py
browser/      Playwright: screenshot, click, scris
grounding/    Qwen2.5-VL (unde e un element, citire text)
perception/   YOLO, clasificator, OCR, preprocesare, detect.py (alege familia)
solvers/      cap_*.py (o familie, orice site) + solvere pe tipurile 2captcha
training/     colectare date + antrenare YOLO / clasificator / OCR
scripts/      solve.py, run_2captcha.py, try_solver.py
docs/         diagrame, ghid de prezentare, figuri
```

## 7. Teste

```bash
python -m pytest -q tests
```
