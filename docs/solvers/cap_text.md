# Capability TEXT (`solvers/cap_text.py`)

Familie: `Family.TEXT`. Clasa `TextCapability(Capability)`, constructor `__init__(self, grounder)`,
metodă `solve(self, browser, grounder, ch)`.

Citește text distorsionat de scris dintr-o imagine, îl scrie în câmp și trimite — pe **orice** site:
2captcha *Normal* (`/demo/normal`), 2captcha *MTCaptcha* (`/demo/mtcaptcha`), neal.fun *Wiggles*, etc.
Totul prin pixeli/grounding (fără DOM), doar modele locale open-weights. Succesul REAL îl decide
orchestratorul (`agent.verifier.advanced`); capability-ul doar execută și întoarce un `SolveResult`
informativ (textul citit + motorul OCR folosit).

## Cum detectez zona imaginii și câmpul
1. **Câmpul de input**: grounding, pe rând `"text input field"` → `"Answer"` → `"the answer input box"`.
2. **Imaginea cu text**: `ch.region` dacă e dat; altfel grounding
   (`"distorted CAPTCHA text image"` → `"distorted text image"` → `"the captcha text image"`);
   altfel, ca ultimă soluție, banda de deasupra câmpului (`y1-220 .. y1-10`, ca la neal Wiggles).

## Pași (`solve`)
Buclă de până la `MAX_TRIES=4` (necesară pentru MTCaptcha, inofensivă pentru Normal):
1. Crop pe zona imaginii → OCR (vezi mai jos).
2. Dacă citirea are < 3 caractere: apasă iconița refresh (capătul din dreapta al imaginii, ~19px) și reia.
3. Click pe câmp, scrie textul, `wait(2.5)` (MTCaptcha validează asincron în iframe), re-screenshot.
4. **Bifă verde** lângă câmp (MTCaptcha validat) → apasă butonul de trimis și întoarce rezultatul.
5. **Imaginea s-a schimbat singură** (`_diff ≥ 8`) = MTCaptcha a respins textul greșit → reia pe imaginea nouă.
6. Altfel (captcha *Normal* clasic, fără auto-validare) → apasă butonul de trimis, `wait`, și dacă
   pagina arată un mesaj (`verifier.check`) sau butonul a fost găsit, întoarce rezultatul;
   dacă nu, golește câmpul, cere imagine nouă și reia.

Butonul de trimis: întâi `ch.submit_label` (dacă există), apoi `"Check"`, `"Verify"`, `"Submit"`
prin `solvers.base.click_label` (grounding, fără DOM).

## OCR (`_read`)
- **Primar: Qwen2.5-VL-3B** (local, prin Ollama) cu **margine albă de 40px** — obligatorie: fără ea citește
  „N9H5K” în loc de „W9H5K”. Două prompturi alternate pe reîncercări (temperatura 0 → același rezultat
  pe aceeași imagine, deci variem promptul).
- **Linii colorate de zgomot** (ex. neal Wiggles: text albastru peste linii roșii) — detectate cu
  `_has_color_noise` (pixeli roșu-dominanți ȘI albastru-dominanți). Atunci izolez canalul albastru
  (`_isolate_blue`: păstrez unde B − R > 25) → text negru pe alb, apoi OCR cu promptul pentru Wiggles.
  Pe 2captcha (text gri/negru) nu se declanșează.
- **Alternativă: CRNN+CTC al echipei** (`perception.ocr.OCR`, `weights/ocr.pt`) — folosit când grounder-ul
  n-are `ask` (ex. DomGrounder) sau când Qwen întoarce gol. Plasa de siguranță: pe stilul 2captcha/MTCaptcha
  dă slab (0/5..0/12 pe imagini reale), de aceea nu e primar.
- **Normalizare** (`_clean`): litere chirilice vizual identice → latine (Qwen dă uneori „ксър” pentru
  „kCbP”); păstrez doar ASCII alfanumeric, fără spații.

## Rezultate măsurate (2captcha, `.venv/bin/python -m runs.scratch_cap_text.test_cap_text 5`) — pe backend-ul MLX anterior; de revalidat pe Ollama
Verificare REALĂ cu `agent.verifier.advanced()` (semnătura paginii înainte vs. după; pe 2captcha,
mesajul „captcha is passed successfully”).

- `/demo/normal`: **5/5** (toate „W9H5K” din prima, prin Qwen-p1 + Check)
- `/demo/mtcaptcha`: **4/5** (3× din prima, 1× din a doua încercare; eșecul: OCR greșit „fSxie”,
  fără bifă verde)
- Total: **9/10**

Notă: pagina demo `/demo/normal` servește mereu ACEEAȘI imagine („W9H5K”), deci 5/5 validează fluxul
pe o singură imagine distinctă. MTCaptcha servește imagini variate la fiecare încărcare → 4/5 e mai
reprezentativ pentru OCR.

## Limitări
- **neal.fun NU e testabil** din cod: poarta Cloudflare o trece omul manual. Logica Wiggles
  (izolare albastru) e portată din `solvers/web_agent._do_wiggles`, dar nu e măsurată aici.
- MTCaptcha depinde de timing-ul validării asincrone (`wait(2.5)`); pe conexiuni lente poate rata bifa.
- OCR-ul pe font puternic deformat (Wiggles, Qwen 3B) rămâne cea mai slabă verigă.
- Fallback-ul „banda de deasupra câmpului” presupune imaginea deasupra input-ului (valabil pe neal
  și pe multe site-uri); layout-uri exotice pot cere `ch.region` din detector.
