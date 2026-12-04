# Capability ROTATE (`solvers/cap_rotate.py`)

Familie: `Family.ROTATE`. Rezolvă provocările „rotește imaginea până e dreaptă”
(2captcha Rotate, neal Rotation și orice widget rotativ cu două săgeți).
Tot ce face vine din pixeli (screenshot + grounding), niciodată DOM.

## Detectarea zonei / țintei
- **Widget din pixeli** (`perception/rotate_angle.find_widget`):
  `cv2.HoughCircles` găsește cercul imaginii; cele două săgeți sunt componentele
  întunecate din banda orizontală, stânga și dreapta cercului.
- **`ch.region`**: dacă detectorul dă o zonă, căutăm widget-ul doar în crop-ul ei
  (cu ~40px pad) și translatăm coordonatele înapoi în ecran — util pe pagini cu
  mai multe cercuri. Dacă regiunea e prea strânsă, cădem înapoi pe tot ecranul.
- Nu există „țintă” (ca la grilă); ținta e orientarea dreaptă.

## Pașii
1. `find_widget` → cerc + săgeata stângă + săgeata dreaptă (coordonate absolute).
2. **Pas + sens prin probă**: un click pe săgeata stângă; `measure_delta` compară
   discul decupat înainte/după (potrivire MSE pe ±90°) → gradele orar per click
   și sensul. Dacă |delta| < 5° → eroare „click did not rotate”.
   **Unghiul NU e hardcodat** — pasul se măsoară la fiecare rulare.
3. **Orientarea dreaptă** (`best_angle`, CLIP ViT-L/14 zero-shot): scorează fiecare
   rotire multiplu-de-pas; prompturi „upright” minus „rotated/upside-down”, mediate
   cu oglindirea și cu o margine albă de 30px. Întoarce unghiul-țintă orar.
4. Alegem săgeata care ajunge în unghiul-țintă din mai puține click-uri (`n_left`
   vs `n_right`), dăm acele click-uri, apoi **submit** prin grounding:
   `ch.submit_label` dacă e setat, altfel încearcă „Check” → „Verify” → „Submit”.

## Modele
- **CLIP** `openai/clip-vit-large-patch14` (open-weights, local), rulat pe MPS/CPU.
  **Memorie ~1.7 GB** → testele sub `gpu_lock`.
- **Qwen2.5-VL-3B** (grounder) doar pentru localizarea butonului de submit.
- OpenCV pentru cerc/săgeți/măsurarea pasului (fără model antrenat).

## Contract
`RotateCapability(grounder)` · `solve(browser, grounder, ch) -> SolveResult`.
`success` din SolveResult e mereu `False` informativ; verdictul REAL îl dă
orchestratorul prin `verifier.advanced()`. `answer` conține
`{target_deg, step_deg, clicks, submit}`.

## Rezultate măsurate (2captcha /demo/rotatecaptcha)
Vezi raportul final / `runs/scratch_cap_rotate/test_passrate.py` (sub `gpu_lock`,
verdict `verifier.advanced`). Smoke-ul `smoke.py` confirmă detecția widget-ului.

## Limitări
- Depinde de HoughCircles: layout-uri fără cerc clar sau cu contrast mic al
  săgeților pot rata detecția.
- CLIP zero-shot poate greși pe imagini ambigue (simetrice, fără „sus” clar);
  marginea albă + medierea cu oglinda reduc, dar nu elimină.
- Presupune pas unghiular constant per click (valabil pe widget-urile uzuale).
