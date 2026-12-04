# Cloudflare Turnstile

Pagina: `https://2captcha.com/demo/cloudflare-turnstile`. Solver: `solvers/turnstile.py` (`TurnstileSolver`).

## Cum arată CAPTCHA-ul
- Două taburi sus: „Cloudflare Turnstile” (activ) și „Cloudflare Challenge”.
- Widget-ul de ~300×65 px (aprox. x 354–654, y 348–412 la 1280×900) e într-un iframe `challenges.cloudflare.com`:
  un checkbox, textul „Verify you are human” și logo-ul CLOUDFLARE. Sub el, o bandă roșie
  „For testing only. If seen, report to site owner”.
- Pagina folosește **sitekey-ul de test** Cloudflare `3x00000000000000000000FF` („forces interactive challenge”):
  nu trece singur, cere un click pe checkbox, după care trece întotdeauna (`result_with_testing_key: true`).
- După click, widget-ul afișează în ~1 s o bifă verde și „Success!”. Dedesubt sunt butoanele **Check** și **Reset**.
- După Check apare „Captcha is passed successfully!” și un JSON cu răspunsul serverului (`"error-codes": []`, `"success": true`).

## Abordare
1. Așteptăm ~1.5 s, facem screenshot și căutăm cu Qwen-VL `locate(img, "Verify you are human")` (până la 3 încercări,
   pentru că scriptul Cloudflare se încarcă asincron). Dacă eticheta lipsește, dar Qwen găsește „Success!”, considerăm că
   a trecut singur (auto-pass) și sărim click-ul.
2. Click pe checkbox: pătratul e la stânga etichetei, așa că dăm click la `label.x1 - max(18, 1.2·înălțime)`, pe mijlocul
   rândului. `browser.click` deja mișcă mouse-ul în 8–20 pași. (Qwen nu recunoaște fiabil iconițe de ~20 px, de aceea
   derivăm poziția din eticheta de text, pe care o găsește sigur.)
3. Așteptăm succesul pe pixeli, fără model: în zona din jurul checkbox-ului numărăm pixelii verde saturat
   (`g>100, g-r>50, g-b>30`); peste 2% = bifă verde. Măsurat: 0.0 înainte, 0.053 după. Timeout 20 s.
   Filtrul exclude fundalul turcoaz al paginii și butonul lime „Sign up”.
4. `click_label(browser, grounder, "Check")` și așteptăm 2 s; verdictul îl dă verifier-ul.

Modele: doar Qwen2.5-VL-3B (2 apeluri: eticheta și butonul Check). Niciun DOM în solver.

## Rezultate
Rulate cu `runs/scratch_turnstile/try_fixed.py`, un wrapper peste `scripts.try_solver` care loghează ambele verdicte
(vezi bug-ul verifier-ului mai jos). Fiecare încercare reîncarcă pagina.

| Mod | N | PASS real (mesaj de succes pe pagină) | PASS după `agent/verifier.py` actual | Timp mediu |
|---|---|---|---|---|
| headless | 5 | **5/5** | 0/5 (fals negativ, verifier-ul vechi) | 22.3 s |
| headed (`--show`) | 5 | **5/5** | 5/5 (verifier-ul deja corectat) | 22.8 s |

Headless și headed se comportă la fel aici, pentru că sitekey-ul de test nu face detecție de bot.

## Limitări și riscuri
- **Pagina demo folosește sitekey-ul de test**: trece mereu după click. Pe un site real cu sitekey de producție,
  Cloudflare evaluează browserul (Playwright/headless pot fi marcați) și poate cere un challenge sau poate refuza.
  Nu am implementat (și nu implementăm) stealth / spoofing de fingerprint, deci pe un Turnstile real rezultatul nu e garantat.
- Poziția checkbox-ului e derivată geometric din etichetă; dacă Cloudflare schimbă layout-ul (ex. limba sau tema dark),
  offset-ul poate rata. Heuristica verde depinde de culoarea bifei.
- Varianta „Cloudflare Challenge” (al doilea tab, pagină interstițială) nu e acoperită.
- Timpul (~22 s) vine aproape în întregime din cele 2 apeluri Qwen + încărcarea widget-ului.

## Schimbări cerute în cod comun
- **`agent/verifier.py`: bug care dădea fals FAIL pe Turnstile (deja corectat în working tree în timpul testelor, exact ca mai jos; rămâne de comis).** După succes, pagina afișează JSON-ul cu `"error-codes": []`,
  iar substring-ul `"error"` din `FAILURE` se potrivește înaintea mesajului de succes. Propunere: verificăm întâi `SUCCESS`
  (mesajul „captcha is passed successfully” e neambiguu), apoi `FAILURE`:
  ```python
  if any(s in head for s in SUCCESS):
      return True
  if any(s in head for s in FAILURE):
      return False
  ```
  Altfel, cu verifier-ul actual, `try_solver` raportează 0/5 deși pagina arată succes de fiecare dată.

## Înregistrare
```python
from solvers.turnstile import TurnstileSolver
register(TurnstileSolver(grounder))
```
