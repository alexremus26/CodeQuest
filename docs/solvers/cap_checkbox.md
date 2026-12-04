# Capability: CHECKBOX (`solvers/cap_checkbox.py`)

Familie: `Family.CHECKBOX`. Rezolvă provocarea „casetă de bifat lângă o etichetă” pe **orice site**:
Cloudflare Turnstile, reCAPTCHA v2 (pasul checkbox), și orice widget cu o etichetă de tip
„I'm not a robot” / „Verify you are human”. Doar pixeli + grounding, fără DOM.

Cod refolosit (mutat, nu rescris): `solvers/turnstile.py` (bifa verde pe pixeli) și
`solvers/web_agent.py::_do_checkbox` (offset-ul de la etichetă la casetă).

## Cum detectează ținta
1. **Eticheta** o găsește grounder-ul (Qwen2.5-VL-3B) cu interogare pe text exact, încercând pe rând:
   `"Verify you are human"`, `"I'm not a robot"`, `"I am not a robot"`, `"I'm a human"`, `"I am human"`.
   Widget-ul se randează asincron (scriptul Cloudflare/Google), deci reîncercăm de până la 4 ori cu
   pauze de 1.5 s.
2. **Caseta de bifat** e în stânga textului, pe aceeași linie. Qwen nu localizează fiabil iconițe de
   ~20 px, așa că punctul de click îl calculăm dintr-un **offset proporțional cu înălțimea etichetei**:
   `cx = label.x1 - max(28, 1.7 * label.height)`, `cy = centrul vertical al etichetei`.
   Fiind proporțional, offset-ul funcționează la rezoluția browserului **live 1280×900**
   (`device_scale_factor=1`, deci screenshot-ul e exact la rezoluția paginii), nu doar pe capturi retina.

## Pași (metoda `solve`)
1. găsește eticheta (reîncercări pentru randarea asincronă);
   dacă nu o găsește dar vede „Success!”, tratează ca auto-pass;
2. click pe punctul casetei calculat din offset;
3. așteaptă bifa verde: numără pixelii verde-saturat (`g>100 & g-r>50 & g-b>30`, exclude turcoazul
   paginii și butoanele lime) într-un pătrat în jurul punctului de click; prag `0.015`, timeout 12 s;
4. dacă există buton separat de trimis, îl apasă: întâi `ch.submit_label`, apoi `"Check"`/`"Verify"`/`"Submit"`
   prin `solvers.base.click_label`.

`solve` întoarce `SolveResult(success=False, answer=...)` — verdictul real îl dă `verifier.advanced()`
din orchestrator (ca la toate solverele interactive). `answer` e informativ:
`"clicked"` / `"clicked+green"` / `"...+Check"` / `"auto-pass"`.

## Model
- Grounding: `grounding/qwen_vl.py` (Qwen2.5-VL-3B, 4-bit MLX, local). Fără alte modele.
- Bifa verde: heuristică pe pixeli (NumPy), fără model.

## Rezultate măsurate (2captcha, headless, sub gpu_lock)
Vezi `runs/scratch_cap_checkbox/test_caps.py`. Verificare cu `agent.verifier.advanced()`.

<!-- COMPLETAT_DUPA_MASURARE -->

## Limitări
- Depinde de citirea etichetei de către Qwen; dacă widget-ul nu s-a randat încă, reîncercările acoperă
  asta, dar un widget invizibil (ex. ascuns până la scroll) nu e găsit.
- reCAPTCHA v2: după checkbox apare adesea o grilă de imagini; capability-ul CHECKBOX rezolvă doar pasul
  casetei, nu grila (aia e `Family.IMAGE_GRID`).
- Offset-ul presupune că eticheta e la dreapta casetei (layout standard LTR). Pentru layout RTL ar trebui
  oglindit.
