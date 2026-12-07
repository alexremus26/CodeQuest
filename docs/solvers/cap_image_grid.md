# Capability: IMAGE_GRID (`solvers/cap_image_grid.py`)

Rezolvă provocările „select all squares with X” (grilă 3×3 și 4×4) pe **orice** site:
2captcha reCAPTCHA v2, neal.fun „I'm Not a Robot” (Stop Signs, Vegetables) etc.
Un singur cod, doar pixeli + grounding, fără DOM. `family = Family.IMAGE_GRID`.

## Contract

```python
ImageGridCapability(grounder)
    .solve(browser, grounder, ch: Challenge) -> SolveResult
```

Nu știe pe ce site rulează — primește doar `browser`, `grounder` și `Challenge`.
Succesul REAL îl decide orchestratorul prin `verifier.advanced()`; `solve` întoarce un
`SolveResult` informativ (`answer` = lista de selecții pe fiecare rundă), ca restul solverelor.

## Pașii

### 1. Ținta (`_target_from_challenge`)
Obiectul de selectat, canonicalizat la o clasă cunoscută (`recaptcha_v2_clip.canonical`,
ex. „vegetables” → `vegetable`, „a fire hydrant” → `fire hydrant`). Surse, în ordine:
1. `ch.target` (dacă detectorul l-a pus deja);
2. `ch.extra["instruction"]` — instrucțiunea citită la detect, parsată cu `_parse_header`
   (prinde și flagul **dinamic** din „click verify once there are none left”);
3. antetul albastru citit pe loc cu grounder-ul (Qwen-VL, `HEADER_PROMPT`) + `_parse_header`.

La rundele 2+ (2captcha dă 4–6 grile la rând) ținta se **re-citește** din antet de fiecare dată.

### 2. Geometria grilei (`_layout`) — merge pe AMBELE stiluri de antet
Popup-ul are antet albastru, dedesubt grila pătrată (aceeași lățime), împărțită de linii albe
în 3×3 / 4×4, iar jos butonul Verify/Skip. Detecția e pur pe pixeli:
- întâi **`perception.recaptcha_v2_layout.find_layout`** — reglat pe Google-blue `#1a73e8`
  (prag strict `|px − [26,115,232]| < 40`); dă și bbox-ul butonului Verify;
- dacă dă `None`, **`solvers.web_agent.neal_layout`** — antetul cornflower-blue al neal
  (`~[102,148,218]`, prag mai larg).

Ordinea contează: `neal_layout` ar prinde și albastrul Google (prag larg), dar `find_layout`
nu prinde cornflower, deci întâi cel strict. Dacă niciunul nu detectează grila →
`SolveResult(error="image grid not detected in pixels")` (eșec grațios).
Numărul de coloane (3 vs 4) vine din numărul de separatoare albe interioare.

### 3. Scor per tile (`RecaptchaV2Solver._classify`, refolosit)
- **YOLO11x-seg** (open-weights, COCO) dacă `yolo.supports(target)` — mașini, autobuze,
  fire hydrant, stop sign, traffic light, bicycle, motorcycle, boat, parking meter:
  - **4×4**: segmentez toată poza grilei o dată; un pătrățel e pozitiv dacă masca obiectului
    îi acoperă ≥ 2% (`grid_mask_fraction`);
  - **3×3**: confidența clasei pe fiecare tile (`tile_scores`), prag `0.10`;
  - CLIP strict (`≥0.30`) ca supliment, pentru obiectele mici pe care YOLO le ratează.
- **CLIP zero-shot** (`openai/clip-vit-large-patch14`) pentru restul claselor fără echivalent
  COCO — `vegetable` (neal), `crosswalk`, `stairs`, `bridge`, `chimney`, `mountain`...:
  softmax peste ținta + celelalte clase reCAPTCHA + fundal; prag `0.15` (3×3) / `0.20` (4×4);
  se ia max între tile brut și tile cu median 3×3 (scoate zgomotul granulat al Google).

### 4. Click + „none left” + Verify (`_round`, `_click_verify`, `_click_final`)
- se sar tile-urile deja selectate (cerc albastru cu bifă în colț — `_selected`);
- dacă pagina a afișat „please select all matching / also check the new images” (`_error_shown`),
  se intră în **relax** (praguri 3× mai mici, cel puțin cel mai probabil tile);
- click pe tile-urile pozitive;
- **dinamic** („none left”): tile-urile înlocuite sunt așteptate să se stabilizeze
  (`_wait_stable`, altfel CLIP vede poza veche semi-transparentă) și reverificate până nu mai
  e niciun pozitiv (max 6 cicluri);
- se apasă **Verify**: butonul albastru din layout dacă e detectat (2captcha), altfel prin
  grounding (`ch.submit_label` → "Verify" → "Check" → "Submit") — neal n-are buton în layout;
- bucla reia cât timp se mai detectează o grilă (max 10 runde / 300 s);
- la final, DOAR pe fluxul Google (`_google`), se apasă **Check** care trimite formularul demo
  2captcha (pe neal nivelul avansează singur după Verify, deci nu căutăm Check — altfel
  grounding-ul ar face scroll inutil pe pagină).

## Ce am refolosit (nu am rescris)
`perception.recaptcha_v2_{layout,yolo,clip}`, `solvers.web_agent.neal_layout`, și din
`solvers.recaptcha_v2`: `_classify`, `_wait_stable`, `_click_tiles`, `_read_header`,
`_selected`, `_error_shown`, `_parse_header` (prin compoziție cu un `RecaptchaV2Solver` intern).
Atins doar `solvers/cap_image_grid.py` + acest fișier.

## Modele
- Qwen2.5-VL-3B servit de Ollama — citit antet/instrucțiune (grounder-ul proiectului);
- YOLO11x-seg (`weights/recaptcha_v2_yolo11x-seg.pt`) — clasele COCO;
- CLIP ViT-L/14 — zero-shot pentru restul claselor. Toate locale, open-weights.

## Rezultate MĂSURATE (pe backend-ul MLX anterior; de revalidat pe Ollama)

### Offline (determinist, fără Google) — `runs/scratch_cap_grid/offline_eval.py`
Pe screenshot-urile reCAPTCHA v2 etichetate manual (`runs/scratch_recaptcha_v2/`), validând
`_layout` + scorarea prin capability:

- **layout detectat: 16/16** (find_layout a prins toate screenshot-urile 2captcha, 3×3 și 4×4);
- **grile exact corecte: 9/16** (metrică strictă: toată grila identică cu eticheta);
- **tile-uri: precision 0.87, recall 0.89** (tp=41, fp=6, fn=5).

Cifrele coincid cu scorarea din `RecaptchaV2Solver` (capability-ul o refolosește identic) → wiring
corect. Greșelile sunt obiecte mici ratate (car c03/c11, bicycle 4×4) și fals-pozitive YOLO pe bus
4×4 — comportamentul cunoscut al modelelor, nu al capability-ului.

### Live 2captcha (end-to-end) — `runs/scratch_cap_grid/live_2captcha.py`
Checkbox „I'm not a robot” → grilă → `cap.solve` → `verifier.advanced`, sub `gpu_lock`:

1 încercare măsurată (deadline de echipă → fără batch mai mare): **0/1 PASS**, 117.9 s.
Pipeline-ul s-a executat COMPLET end-to-end: grilă `bicycle` 3×3 dinamică detectată →
tile-uri `[6, 8]` → reverificare „none left” (`[6]` → `[]`) → Verify → încă două runde `bicycle`
fără pozitive → Check final. Google a continuat să ceară (n-a trecut): `bicycle` e clasa cu cel
mai slab recall (confirmat și offline: obiecte mici ratate). Un singur challenge nu e semnificativ
statistic — Google variază dificultatea; solverul de bază `RecaptchaV2Solver` a măsurat anterior
1/1 PASS în 271 s / 9 runde pe aceeași pagină. Reluat cu `runs/scratch_cap_grid/live_2captcha.py --n N`.

## Limitări
- **neal.fun**: are poartă Cloudflare → nu e testabil automat; nu există screenshot-uri neal
  în repo pentru validare offline. Suportul neal e prin construcție: `neal_layout` (fallback de
  layout), `canonical("vegetable")` + CLIP, Verify prin grounding, fără click final „Check”.
  Trebuie validat manual cu `scripts/solve.py` (omul trece poarta).
- Google limitează rata: challenge-urile 4×4 „no bounding box” și cele obscure (mountains,
  bridges) rămân cele mai grele; YOLO ratează obiecte mici, CLIP are fals-pozitive pe clase
  ambigue. Rata reală variază de la o trecere la alta (Google schimbă dificultatea).
- Citirea antetului depinde de Qwen-VL 3B; dacă instrucțiunea e prost citită, `canonical`
  întoarce `None` și runda e marcată „unknown target” (reCAPTCHA: se reîncarcă provocarea).
