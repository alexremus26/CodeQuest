---
theme: default
layout: cover
class: hero
title: "CodeQuest — agent autonom pentru CAPTCHA"
info: |
  Prezentare tehnică — AI Agent Hackathon 2026
highlighter: shiki
lineNumbers: false
transition: slide-left
mdc: true
colorSchema: light
aspectRatio: 16/9
drawings:
  persist: false
fonts:
  sans: Inter
  mono: JetBrains Mono
---

<div class="badge">AI Agent Hackathon 2026</div>

# CodeQuest

## Un agent autonom care rezolvă CAPTCHA-uri în browser

<div class="mt-12 text-sm tracking-wide opacity-70">
perception · grounding · solvers · orchestration
</div>

<!--
30 sec. Cine suntem + promisiunea: un agent care vede pagina, decide ce să facă
și acționează — fără API-uri comerciale și fără hardcoding.
-->

---
layout: default
---

# Ce veți vedea

<div class="grid grid-cols-2 gap-x-12 gap-y-6 mt-8 text-lg">

<div>
<div class="text-teal-700 font-semibold">01 · Problema</div>
8 tipuri de CAPTCHA, un singur agent
</div>

<div>
<div class="text-teal-700 font-semibold">02 · Arhitectura</div>
straturi cu dependențe doar în jos
</div>

<div>
<div class="text-teal-700 font-semibold">03 · Percepție</div>
YOLO + EfficientNet + OCR (CRNN+CTC)
</div>

<div>
<div class="text-teal-700 font-semibold">04 · Grounding</div>
Qwen2.5-VL: „unde e X?” → bbox
</div>

<div>
<div class="text-teal-700 font-semibold">05 · Orchestrare</div>
agent LLM + fallback determinist
</div>

<div>
<div class="text-teal-700 font-semibold">06 · Rezultate</div>
metrici pe dataset, pe site-ul real și demo
</div>

</div>

<!--
Agenda scurtă. Spune că partea interesantă e la 03–05: cum trecem de la
„model bun pe dataset” la „model bun pe site-ul real”.
-->

---
layout: two-cols
---

# Problema

<div class="mt-4 space-y-4 text-base">

<div>
<b>8 tipuri de CAPTCHA</b> pe 2captcha: text, click pe imagine, rotire,
Turnstile, reCAPTCHA v2/v3, MTCaptcha.
</div>

<div>
<b>Un solver hardcodat nu scalează.</b> Fiecare tip are altă interacțiune:
tastare, click pe coordonate, drag, checkbox, audio.
</div>

<div>
<b>Un LLM singur nu vede pixelii.</b> Combinăm un model de limbaj pentru
decizie cu modele de viziune pentru percepție și grounding.
</div>

<div class="text-sm opacity-75">
Constrângeri: browser <b>headed</b> · doar modele <b>open-weights</b> ·
<b>fără hardcoding</b> · totul logat în <code>runs/attempts.jsonl</code>
</div>

</div>

::right::

<div class="ml-6 mt-6">
<table class="text-sm">
<thead><tr><th>Tip</th><th>Interacțiune</th></tr></thead>
<tbody>
<tr><td>Normal</td><td>tastează text</td></tr>
<tr><td>Click</td><td>click pe obiecte</td></tr>
<tr><td>Rotate</td><td>drag / rotire</td></tr>
<tr><td>Text</td><td>răspuns liber</td></tr>
<tr><td>Turnstile</td><td>checkbox / challenge</td></tr>
<tr><td>reCAPTCHA v2</td><td>checkbox + grilă</td></tr>
<tr><td>reCAPTCHA v3</td><td>score, fără UI</td></tr>
<tr><td>MTCaptcha</td><td>text distorsionat</td></tr>
</tbody>
</table>
</div>

<!--
Pune accent pe diversitate: nu e un singur model, e un sistem.
Constrângerile vin din regulament și din realitate (Turnstile/reCAPTCHA
detectează headless).
-->

---
layout: default
---

# Arhitectura pe straturi

```mermaid {scale: 1}
flowchart LR
  A["agent/"] --> S["solvers/"]
  S --> P["perception/"]
  S --> G["grounding/"]
  S --> B["browser/"]
  P --> C["core/"]
  G --> C
  B --> C
  T["training/"] -. weights .-> P

  classDef layer fill:#e6f4f5,stroke:#0e7c86,stroke-width:1.5px,color:#0b3b42;
  class A,S,P,G,B,C,T layer;
```

<div class="grid grid-cols-3 gap-4 mt-4 text-sm">
<div><b>Dependențe doar în jos</b><br/>agent → solvers → percepție → core</div>
<div><b>Mock-uri pentru paralel</b><br/>aceleași contracte, implementări schimbabile</div>
<div><b>Training separat</b><br/>produce weights; nu e importat la runtime</div>
</div>

<!--
Explică de ce straturile: fiecare echipă poate lucra în paralel.
Contractele din core/types.py (BBox, Detection, SolveResult) sunt stabile.
-->

---
layout: two-cols
---

# Arhitectura

diagrama completă a agentului

<div class="mt-6 space-y-3 text-sm">

- **Orchestrator LLM** + fallback determinist
- **Tools** pentru fiecare acțiune
- **Ochii**: Qwen-VL, YOLO, EfficientNet
- **Mâini**: Playwright, browser headed
- **Offline**: colectare + antrenare YOLO

</div>

::right::

<img src="/architecture-diagram.png" class="arch-right" />

<div class="text-xs opacity-60 mt-1">
sursa: <code>docs/architecture.html</code>
</div>

<!--
Slide de detaliu: arată diagrama completă, apoi revino la slide-ul de pipeline.
Nu citi tot; indică cele 4 zone: agent, tools, mâini, offline.
-->

---
layout: default
---

# Starea pe componente

<img src="/architecture-status.png" class="w-full rounded-lg shadow" />

<div class="text-xs opacity-60 mt-3">
sursa: diagrama echipei · <code>docs/architecture.html</code>
</div>

<!--
Starea la zi, direct din diagrama echipei. Onestitate: 7 solveri încă în lucru.
-->

---
layout: default
---

# Pipeline-ul unei încercări

```mermaid {scale: 0.9}
flowchart LR
  S[screenshot] --> D[detect widget]
  D --> E[extract crop]
  E --> P[preprocess]
  P --> C[classify tip]
  C --> SO[solve]
  SO --> V[verify]
  V -->|fail| R[retry]
  R --> S
  V -->|pass| OK[done]
```

```python
det = detector.detect(screenshot)
crop = extractor.crop(screenshot, det.bbox)
challenge = classifier.predict(crop)

result = registry[det.type].solve(browser, det)
if not verifier.check(browser):
    retry()
```

<!--
Aici se vede bucla: detect → extract → preprocess → classify → solve → verify.
Verifier-ul citește mesajul paginii („Captcha is passed successfully!”).
-->

---
layout: two-cols
---

# Percepție: detector + clasificator

<div class="mt-4 space-y-4 text-base">

<div>
<b>YOLO11n — detector de widget</b><br/>
8 clase · ~50 ms · live <b>0.98</b>
<div class="text-sm opacity-70 mt-1">
Bug reparat: Ultralytics tratează array-urile numpy ca BGR. Se trimite
imaginea PIL direct → încrederea 0.53 → 0.98.
</div>
</div>

<div>
<b>EfficientNet-B0 — clasificator</b><br/>
18 clase din dataset · <b>90/90</b> pe test
<div class="text-sm opacity-70 mt-1">
<code>ResizePad</code> (pad la pătrat) e corect; resize simplu ar da 83/90.
</div>
</div>

<div class="text-sm border-l-4 border-amber-500 pl-3">
<b>Gap pe real:</b> orice crop primește una din cele 18 clase. Un crop Normal
iese <code>classic_character</code> cu &gt;0.9 → e nevoie de prag de
încredere / clasă <code>other</code>.
</div>

</div>

::right::

<div class="ml-6 mt-8 text-sm">
<div class="rounded-lg bg-slate-50 border border-slate-200 p-4">
<div class="font-semibold mb-2">Ce antrenăm</div>
<ul class="space-y-1">
<li>EfficientNet-B0 · 18 clase</li>
<li>YOLO11n · widget + tip</li>
<li>OCR CRNN · text</li>
</ul>
</div>

<div class="mt-4 rounded-lg bg-teal-50 border border-teal-200 p-4">
<div class="font-semibold mb-2">Regulă de aur</div>
Trimite <b>PIL</b> la Ultralytics. Dacă folosești numpy, convertește BGR.
</div>
</div>

<!--
Detectorul și clasificatorul sunt nivelul 1 și 2. Clasificatorul e bun pe
dataset, dar pe crop-uri reale are nevoie de „unknown”. Nu ascunde limitarea.
-->

---
layout: default
---

# Percepție: OCR — de la dataset la site-ul real

<div class="grid grid-cols-2 gap-10 mt-2">

<div>

### Model

- **CRNN + CTC**, ~8.7M parametri
- input **40×192**, output 4–7 caractere
- 62 clase: `0-9A-Za-z` (case-sensitive)

### Gap-ul de domeniu

| | dataset | 2captcha Normal |
|---|---|---|
| litere | pline, albastru-gri | **contur roșu + umbră 3D** |
| lungime | 6 | **5** |
| fundal | linii subțiri | puncte colorate, JPEG |

</div>

<div>

### Rezolvarea



- **Lungimi variabile**: collate custom + `target_lengths` pentru CTC
- **Date sintetice** în stilul real: 5 fonturi grele, fill alb, contur, umbră, overlap, zgomot
- **Mixare** cu datasetul prin `--extra-root`
- **TTA 3 view-uri**: original + median3 + invert, fuziune pe poziție
- **Height-agnostic** (medie pe înălțime)



<div class="mt-4 text-sm opacity-70">
Imaginea reală de pe 2captcha e identică la fiecare încărcare → folosită
<b>doar la test</b>, niciodată la antrenare.
</div>

</div>

</div>

```python
reader = OCR("weights/ocr.pt")
text = reader.read(crop)   # TTA 3 view-uri
```

<!--
Povestea OCR e cea mai bună parte tehnică: nu am antrenat pe imaginea reală.
Am generat date sintetice în stilul real și am adăugat TTA.
-->

---
layout: default
---

# OCR — rezultate

<div class="grid grid-cols-4 gap-3 mt-2 text-center">
<div class="metric-card">
<div class="metric">W9H5K</div>
<div class="metric-label">2captcha real · corect</div>
</div>
<div class="metric-card">
<div class="metric">97.37%</div>
<div class="metric-label">real held-out</div>
</div>
<div class="metric-card">
<div class="metric">95.3%</div>
<div class="metric-label">dataset · TTA</div>
</div>
<div class="metric-card">
<div class="metric">100%</div>
<div class="metric-label">Arial Black · 30/30</div>
</div>
</div>

<img src="/ocr-real-curves.png" class="w-full mt-4 rounded-lg shadow" />

<div class="text-xs opacity-60 mt-2 text-center">
97.37% = rândurile reale din testul combinat, nefolosite la antrenare ·
grafic pe etape: sintetic → multi-font → H-rich → overlap → bigram H5
</div>

<!--
Aici e slide-ul de metrici. W9H5K e dovada pe site-ul real.
97.37% e pe rânduri reale held-out; 95.3% pe split-ul clasic cu TTA.
Curba arată adaptarea pe etape, nu un singur run.
-->

---
layout: two-cols
---

# Grounding: Qwen2.5-VL

<div class="mt-4 space-y-4 text-base">

<div>
<b>Qwen2.5-VL-3B · Ollama</b><br/>
rulează local prin Ollama; întoarce bbox-uri pentru o interogare text.
</div>

<div>
<b>Coarse-to-fine</b><br/>
screenshot întreg → găsește zona → crop + zoom → re-întreabă.
</div>

<div>
<b>Navigare</b><br/>
găsește link-urile din meniul lateral: <b>8/8</b> corecte (măsurat pe MLX; de revalidat pe Ollama).
</div>

<div class="text-sm opacity-75">
Contract: <code>locate(img, query) -&gt; list[BBox]</code><br/>
Mock pentru dezvoltare paralelă; backend real în <code>grounding/qwen_vl.py</code>.
</div>

</div>

::right::

```python
from grounding.qwen_vl import QwenVLGrounder

grounder = QwenVLGrounder()
boxes = grounder.locate(
    screenshot,
    "unde este link-ul către Normal Captcha?",
)
x, y = boxes[0].center
browser.click(x, y)
```

<div class="ml-6 mt-4 text-sm rounded-lg bg-slate-50 border p-4">
Grounding-ul e „ochii” care transformă o descriere în coordonate.
Restul sistemului nu trebuie să știe cum funcționează.
</div>

<!--
Qwen-VL nu se fine-tunează (cerința e operaționalizare; LoRA nu încape în 16GB).
Servit de Ollama (`qwen2.5vl:3b`), pe orice OS. Backend-ul anterior era MLX 4-bit pe M2;
benchmark-ul de atunci a fost sub 30 min (de revalidat pe Ollama).
-->

---
layout: default
---

# Solvers: un sub-agent per tip

<table class="text-sm w-full">
<thead><tr><th>Tip</th><th>Abordare</th><th>Status</th></tr></thead>
<tbody>
<tr><td>Normal</td><td>OCR CRNN+TTA; fallback Qwen-VL</td><td>🟡</td></tr>
<tr><td>Click</td><td>grounding Qwen-VL + click pe coordonate</td><td>🟡</td></tr>
<tr><td>Rotate</td><td>estimare unghi + drag</td><td>⬜</td></tr>
<tr><td>Text</td><td>LLM local + few-shot din CSV</td><td>🟡</td></tr>
<tr><td>Turnstile</td><td>Playwright + euristici</td><td>⬜</td></tr>
<tr><td>reCAPTCHA v2</td><td>grounding + fallback audio/Whisper</td><td>⬜</td></tr>
<tr><td>reCAPTCHA v3</td><td>score + comportament</td><td>✅</td></tr>
<tr><td>MTCaptcha</td><td>OCR + lungimi variabile</td><td>⬜</td></tr>
</tbody>
</table>

<div class="text-xs opacity-60 mt-3">
✅ funcțional · 🟡 parțial · ⬜ în lucru — completați statusul cu rezultatele finale.
</div>

<!--
Fiecare solver e un sub-agent cu același contract: solve(browser, det).
Registry-ul mapează CaptchaType -> Solver. Mock-urile permit lucrul în paralel.
-->

---
layout: default
---

# Orchestrator + verifier

<div class="grid grid-cols-2 gap-10">

<div>

### Bucla



- LLM orchestrator (qwen3-4b-instruct, Ollama) cu tool calling
- buclă ReAct, ≤ **12 pași / 45 s** per decizie
- **fallback determinist** dacă depășește bugetul
- fiecare pas → `runs/attempts.jsonl`



<div class="mt-4 text-sm rounded-lg bg-teal-50 border border-teal-200 p-4">
<b>Verifier</b> citește mesajul paginii:
„Captcha is passed successfully!” → PASS; altfel FAIL și retry.
</div>

</div>

<div>

```python
result = orchestrator.run(page)
# {
#   "type": "normal",
#   "answer": "W9H5K (crnn)",
#   "success": true,
#   "steps": 4,
#   "duration": 6.2
# }
```

<div class="mt-4 text-sm opacity-70">
Log-ul e sursa de adevăr pentru tabelul de metrici:
tip, solver, răspuns, succes, durată, eroare.
</div>

</div>

</div>

<!--
Orchestratorul LLM e flexibil; fallback-ul determinist garantează că nu
rămânem blocați. Totul e logat, deci metricile ies automat.
-->

---
layout: default
---

# Rezultate pe 2captcha

<table class="text-sm w-full">
<thead><tr><th>Tip</th><th>Încercări</th><th>Trecute</th><th>Rată</th></tr></thead>
<tbody>
<tr><td>Normal</td><td>—</td><td>—</td><td>—</td></tr>
<tr><td>Click</td><td>—</td><td>—</td><td>—</td></tr>
<tr><td>Rotate</td><td>—</td><td>—</td><td>—</td></tr>
<tr><td>Text</td><td>—</td><td>—</td><td>—</td></tr>
<tr><td>Turnstile</td><td>—</td><td>—</td><td>—</td></tr>
<tr><td>reCAPTCHA v2</td><td>—</td><td>—</td><td>—</td></tr>
<tr><td>reCAPTCHA v3</td><td>—</td><td>—</td><td>—</td></tr>
<tr><td>MTCaptcha</td><td>—</td><td>—</td><td>—</td></tr>
</tbody>
</table>

<div class="mt-4 text-sm opacity-70">
De completat după run-ul final: <code>python -m scripts.run_2captcha</code> × 8 tipuri.
Tabelul se generează din <code>runs/attempts.jsonl</code>.
</div>

<!--
Slide-ul de rezultate e intenționat cu placeholder-e: echipa completează
cifrele finale. Nu promite rezultate pe care nu le avem încă.
-->

---
layout: center
class: text-center
---

# LIVE DEMO

<div class="mt-6 text-xl opacity-80">
2captcha · Normal Captcha
</div>

<div class="mt-10 grid grid-cols-3 gap-6 text-sm max-w-3xl mx-auto">
<div class="rounded-lg border p-4">
<b>1.</b> navighează la demo
</div>
<div class="rounded-lg border p-4">
<b>2.</b> detectează + citește
</div>
<div class="rounded-lg border p-4">
<b>3.</b> tastează + verifică
</div>
</div>

<div class="mt-10 text-sm opacity-60">
dacă ceva pică: screenshot + log din <code>runs/attempts.jsonl</code>
</div>

<!--
Demo-ul live e pe Normal Captcha. Ai un plan B: screenshot cu W9H5K și log-ul.
Nu citi răspunsul înainte — îl arăți după ce agentul îl produce.
-->

---
layout: two-cols
---

# Engineering & constrângeri

<div class="mt-4 space-y-3 text-base">

<div>
<b>Dev:</b> MacBook M2 8 GB · MPS<br/>
<b>Training:</b> RunPod RTX PRO 4500 32 GB · CUDA
</div>

<div>
<b>Python 3.12 + uv</b>, pytest · <b>21 teste</b> (2 skipped fără weights clasificator)
</div>

<div>
<b>Fără API-uri comerciale</b> · doar modele open-weights rulate de noi
</div>

<div>
<b>Browser headed</b> · screenshot 1280×900, <code>device_scale_factor=1</code>
</div>

</div>

::right::

<div class="ml-6 mt-6 text-sm">

```bash
# training OCR pe GPU
python -m training.train_ocr \
  --root "dataset/dataset/classic character CAPTCHA" \
  --extra-root data/synthetic_style \
  --device cuda --img-height 40 --img-width 192 \
  --epochs 2 --lr 5e-5
```

<div class="mt-4 rounded-lg bg-slate-50 border p-4">
<b>Artefacte:</b> <code>weights/ocr.pt</code>, <code>ocr.onnx</code>,
<code>ocr_ts.pt</code> · nu se pun în git (33 MB fiecare).
</div>

</div>

<!--
Aici arăți rigoarea: teste, logging, reproducibilitate, constrângeri asumate.
M2-ul e suficient pentru dev/inferență; GPU-ul doar pentru training.
-->

---
layout: default
---

# Limitări & pași următori

<div class="grid grid-cols-2 gap-10 mt-4 text-base">

<div>

### Limitări



- Clasificator: lipsește pragul de „unknown” / clasa `other`
- OCR: 4–7 caractere; MTCaptcha cere crop-uri reale
- 7 solveri încă în lucru (Click, Rotate, Turnstile, v2, MTCaptcha…)
- Demo vs producție: selectorii și comportamentul pot diferi



</div>

<div>

### Next



- Colectare crop-uri reale + calibrare praguri
- Benchmark final pe 8 tipuri, generat din `attempts.jsonl`
- Export ONNX + integrare în demo-ul public
- Curbe de învățare finale pentru clasificator (F1, confusion matrix)



</div>

</div>

<!--
Onestitate: spunem ce nu merge încă. Fiecare limitare are un pas concret.
-->

---
layout: center
class: text-center
---

# Mulțumim

<div class="mt-6 text-xl opacity-80">
Întrebări?
</div>

<div class="mt-10 text-sm opacity-60">
github.com/alexremus26/CodeQuest · <code>OCR.md</code> · <code>docs/architecture.html</code>
</div>

<div class="mt-2 text-sm opacity-60">
AI Agent Hackathon 2026
</div>

<!--
Lasă slide-ul pe ecran în Q&A. Ai la îndemână OCR.md și architecture.html.
-->
