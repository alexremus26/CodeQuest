# reCAPTCHA v2 — solver

Pagina: `https://2captcha.com/demo/recaptcha-v2`. Cod: `solvers/recaptcha_v2.py`,
helpere noi `perception/recaptcha_v2_layout.py` (geometrie din pixeli),
`perception/recaptcha_v2_yolo.py` (YOLO11x-seg COCO) și `perception/recaptcha_v2_clip.py` (CLIP zero-shot).

## Cum arată CAPTCHA-ul
- Iframe ~304×78 la (353,278): pătrat gol + „I'm not a robot”, logo reCAPTCHA. Dedesubt butoanele paginii **Check** și **Reset**.
- După click pe pătrat, în sesiunile noastre (Playwright, headless sau nu) apare **întotdeauna** challenge-ul cu imagini, un popup ~400×580 deasupra paginii (la x≈404, y≈25):
  - antet albastru Google (`#1a73e8`): „Select all images with / **a fire hydrant** / Click verify once there are none left.”
    (uneori cu o poză-exemplu în dreapta antetului, ex. la „cars”);
  - grilă pătrată 386×386 de aceeași lățime cu antetul: **3×3** (9 poze diferite) sau **4×4** („Select all squares with …”, o singură poză tăiată, buton SKIP);
  - jos: ↻ (alt challenge), 🎧 (audio), ⓘ, buton albastru VERIFY / SKIP.
- Modul „none left” e **dinamic**: tile-ul apăsat dispare și în locul lui apare (fade lent, ~3–4 s) o poză nouă, care poate conține și ea obiectul.
- Multe tile-uri sunt perturbate intenționat (zgomot puternic, filtre tip „schiță/posterizare”) — anti-ML.
- Clase văzute: bus(es), crosswalks, fire hydrant, cars, bicycles, motorcycles, traffic lights, stairs, tractors. Grilele 4×4 vin adesea în serie (buton NEXT între ele).

## Abordare
1. **Checkbox**: Qwen `locate("I'm not a robot")` (~7 s), apoi din pixeli mergem spre stânga de la text până la marginea gri a pătratului și dăm click în centrul lui (fallback: 26 px la stânga textului).
2. **Detectare challenge + geometrie (fără model, ~10 ms)**: `find_layout` caută în screenshot cea mai înaltă bandă de pixeli `#1a73e8` (antetul; VERIFY e prea îngust ca să fie confundat), grila începe la primul rând ne-alb sub antet și e pătrată, lățimea = antetul; 3×3 vs 4×4 din numărul de coloane albe separatoare; butonul VERIFY/SKIP = pixelii albaștri de sub grilă. Testat pe 12 challenge-uri salvate: 12/12 corect (inclusiv 4×4 și antet cu poză-exemplu).
3. **Ținta**: Qwen `ask` pe crop-ul antetului („Read all the text…”), parsat cu regex → clasă canonică (`canonical()`), plus dacă modul e dinamic („none left”). Cache după hash-ul antetului, ca să nu rechemăm Qwen pe același challenge.
4. **Tile-uri** — două modele open-weights locale, combinate:
   - **YOLO11x-seg** (COCO, `weights/recaptcha_v2_yolo11x-seg.pt`, descărcat automat dacă lipsește) pentru clasele care există în COCO: bicycle, car, motorcycle, bus, boat, traffic light, fire hydrant, parking meter.
     - 3×3: fiecare tile mărit la 320 px; pozitiv dacă clasa țintă e detectată cu conf ≥ 0.10.
     - 4×4: segmentare pe **toată** grila (e o singură poză); pătrățel pozitiv dacă masca obiectului (YOLO conf ≥ 0.05) acoperă ≥ 2% din el. Asta prinde și marginile obiectului, pe care un clasificator per-tile le ratează.
   - **CLIP ViT-L/14** (`openai/clip-vit-large-patch14`): softmax între promptul țintei, celelalte ~14 clase reCAPTCHA și câteva prompturi de „fundal”; scorul = max(tile brut, tile cu filtru median 3×3 — scoate zgomotul granulat adăugat de Google). Pentru clasele non-COCO (crosswalk, stairs, bridge, chimney, palm tree, mountain, tractor) e singurul clasificator (prag 0.15 pe 3×3, 0.20 pe 4×4); pentru clasele COCO e un supliment strict (≥ 0.30) în OR cu YOLO.
   - Dacă Google afișează „Please select all matching images” / „Please also check the new images” (text roșu lung sub grilă, detectat din pixeli), pragurile scad de 3× și se apasă măcar tile-ul cel mai probabil.
   - Tile-urile deja selectate (cerc albastru cu bifă în colț) sunt sărite.
   - De ce nu Qwen per tile: ~7 s × 9 = ~60 s/challenge plus reverificările; YOLO + CLIP fac 9 tile-uri în ~2–3 s.
   - Măsurători offline (tile-uri etichetate manual de mine, pe screenshot-uri salvate):
     | metodă | set | rezultat |
     |---|---|---|
     | CLIP singur, prag 0.2 | 12 challenge-uri 3×3+4×4 (117 tile-uri, 37 poz.) | 28 TP / 0 FP / 9 FN |
     | YOLO singur, conf 0.1 | 13 challenge-uri 3×3 cu clase COCO | 28 TP / 0 FP / 11 FN |
     | **YOLO + CLIP (final)** | 18 challenge-uri (15 × 3×3, 3 × 4×4) | **13/18 grile exact corecte**, 48 TP / 4 FP / 4 FN |
     Greșelile rămase: mașini mici/zgomotoase („cars”), o trecere de pietoni în plus.
5. **Dinamic**: după click, așteptăm până când tile-urile înlocuite nu se mai schimbă între două capturi (fade-in-ul durează 3–6 s; dacă clasificăm prea devreme CLIP/YOLO văd poza veche pe jumătate transparentă și o reapasă — bug observat în prima rundă de teste), reclasificăm **doar** tile-urile apăsate (care s-au înlocuit) și apăsăm din nou pozitivele, până nu mai e niciunul (max 6 cicluri).
6. VERIFY/SKIP/NEXT → dacă popup-ul rămâne (challenge nou sau „Please select all matching images”), repetăm (max 10 runde, buget 300 s). Țintă necunoscută → click pe ↻.
7. Când popup-ul a dispărut: `click_label("Check")` pe pagină; verdictul îl dă verifier-ul.

Fără stealth/fingerprint evasion, fără audio (calea audio nu a fost implementată).

## Rezultate
Toate din `scripts/try_solver recaptcha_v2 ...` (headless), nu estimate. Loturi mici (`--n 1/2`) la cererea coordonatorului (GPU partajat, rulări blocate < 5 min).

| versiune | încercări | PASS | timp (s) |
|---|---|---|---|
| v1: doar CLIP (prag 0.15), așteptare fixă 4 s după click | 5 (+1 de debug) | **0** | 67–103, toate „challenge not solved” |
| v2: + filtru median, + detecție „select all matching”, + așteptare fade-in | 3 (oprit manual pentru GPU) | 0 | 74–166 |
| v3: YOLO11x-seg + CLIP, 4×4 prin segmentare (conf 0.15, 3%) | 2 | 1 | 131 (FAIL, buget), 179 (PASS) |
| **v4 (final)**: 4×4 conf 0.05 / 2%, clasă „taxi” separată, 10 runde | 3 | **2** | 216 (FAIL), 168 (PASS), 271 (PASS) |

**Final: 2/3 PASS (3/5 cumulat v3+v4), ~3–4.5 min pe încercare.** Fiecare încercare a primit
5–9 challenge-uri la rând (mix 3×3 dinamic și 4×4); Google nu dă niciodată bifa directă în sesiunile Playwright.
Eșecurile: s-a terminat bugetul de timp/runde cu Google cerând în continuare challenge-uri („Please try again”).
`--show` nu a fost rulat (GPU-ul era ocupat de demo-ul celorlalte solvere); comportamentul n-ar trebui să difere.

## Limitări și riscuri
- Google decide câte challenge-uri cere; o sesiune Playwright „curată” primește mereu challenge și 5–9 runde la rând → **3–4.5 minute** pe captcha. Agentul principal trebuie să permită un timeout atât de mare. După multe încercări de pe același IP poate apărea „Try again later / automated queries” — atunci solverul nu are ce face (raportează „challenge not solved”).
- CLIP zero-shot ratează obiecte mici/parțiale și imaginile perturbate; o greșeală într-o rundă înseamnă de obicei încă o rundă (sau eșec).
- 4×4: segmentarea YOLO e bună pe obiecte mari, dar ratează obiecte mici/aglomerate (ex. multe motociclete parcate); pentru clase non-COCO 4×4 merge pe CLIP per pătrățel, aproximativ.
- Clase noi pe care nu le-am văzut (ex. „chimneys”, „mountains”) merg doar pe CLIP, netestat live. „cars”/„taxis” sunt cele mai slabe.
- Prima rulare încarcă CLIP (~1.7 GB) + YOLO (~125 MB) pe lângă Qwen; memorie în plus ~2.5 GB.
- Coordonatele grilei presupun popup-ul standard (antet albastru, grilă pătrată sub el); un redesign Google ar strica `find_layout`.
- Greutăți noi: YOLO11x-seg (~125 MB, `weights/recaptcha_v2_yolo11x-seg.pt`, de pe GitHub ultralytics/assets; `ultralytics` era deja instalat) și CLIP ViT-L/14 (~1.7 GB, descărcate în `~/.cache/huggingface`, `HF_HUB_DISABLE_XET=1` a fost necesar la noi); `transformers`/`torch` erau deja instalate. Prima încărcare CLIP ~5 s.

## Schimbări cerute în cod comun
- Niciuna obligatorie. Recomandat: pre-descărcare CLIP în setup (`HF_HUB_DISABLE_XET=1` + `snapshot_download("openai/clip-vit-large-patch14")`) și timeout de solver ≥ 300 s în agent pentru reCAPTCHA v2.

## Înregistrare
```python
from solvers.recaptcha_v2 import RecaptchaV2Solver
register(RecaptchaV2Solver(grounder))
```
