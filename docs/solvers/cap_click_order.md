# Capability CLICK_ORDER (`solvers/cap_click_order.py`)

Familie: `Family.CLICK_ORDER`. Rezolvă „click pe iconițe în această ordine”
(2captcha Click captcha și variante similare). Pozițiile vin DOAR din pixeli
(`perception/click_icons.py`, OpenCV clasic); grounder-ul doar pentru butonul submit.

## Detectarea zonei / țintei
- **Fotografia** (`find_photo`): cel mai mare dreptunghi ~pătrat, gri (saturație mică),
  ne-alb și „plin” → zona unde dăm click.
- **Iconițele-instrucțiune** (`instruction_icons`): banda de deasupra pozei; textul
  e la stânga, iconițele sunt grupurile de după cel mai mare gol orizontal, ordonate
  stânga→dreapta (= ordinea cerută).
- **`ch.region`**: dacă e dată, rulăm pe crop-ul ei (±20px) și translatăm punctele
  înapoi în coordonate de ecran; fallback pe tot ecranul dacă regiunea e prea strânsă.

## Pașii
1. `find_photo` + `instruction_icons` din pixeli.
2. **Potrivire** (`score_maps`): pentru fiecare iconiță, template matching NCC
   (`TM_CCOEFF_NORMED`) peste scări (1.5–2.8×) și rotații (0–345°, pas 15°) vs.
   harta „mai luminos decât vecinătatea” din poză (iconițele din poză sunt albe).
3. Candidați = vârfurile hărților (sau propuneri externe); **asignare unu-la-unu**
   prin permutarea cu scor total maxim → eliminarea reciprocă a confuziilor.
4. Click pe puncte în ordinea instrucțiunii (cu pauză să se randeze markerul
   numerotat), apoi **submit**: `ch.submit_label`, altfel „Check” → „Verify” → „Submit”.

## Modele
- **OpenCV clasic** (fără model antrenat) pentru foto/iconițe/potrivire.
- **Qwen2.5-VL-3B** (grounder) doar pentru butonul de submit (iconițele de ~15px
  din bandă sunt prea mici ca să le recunoască un VLM → folosim CV pentru potrivire).
- Fără GPU greu propriu; testele rămân sub `gpu_lock` fiindcă grounder-ul e partajat.

## Contract
`ClickOrderCapability(grounder)` · `solve(browser, grounder, ch) -> SolveResult`.
`success` e mereu `False` informativ; verdictul REAL îl dă orchestratorul prin
`verifier.advanced()`. `answer` conține `{clicks, scores, submit}`.

## Rezultate măsurate (2captcha /demo/clickcaptcha)
Vezi raportul final / `runs/scratch_cap_click_order/test_passrate.py` (sub `gpu_lock`,
verdict `verifier.advanced`). Smoke-ul `smoke.py` confirmă foto + iconițe + puncte.

## Limitări
- Cea mai fragilă familie: iconițele din bandă au ~15px → formă grosieră;
  potrivirea e sensibilă când poza are multe pete luminoase (flori, bokeh).
- `find_photo` presupune o fotografie pătrată gri texturată; alte layout-uri
  (fundal alb, formă ne-pătrată) pot rata detecția.
- Asignarea prin permutare e O(n!) în numărul de candidați — ok pentru puține
  iconițe (uzual 3), nu pentru zeci.
