# Prezentare Code Quest 2026 — ce intră în fiecare slide

Pentru: cine face slide-urile în template-ul nostru.
Durată: **10–15 minute**, deci **~12–14 slide-uri**, ~1 minut fiecare.
Toate figurile sunt în **`docs/prezentare/`** (în git). Cifrele de mai jos sunt **măsurate**, nu estimate.

Regulamentul cere explicit în prezentare: **logica aplicației (cum sunt îmbinați algoritmii)**, **etapele de dezvoltare**, **arhitectura**, **curbele de învățare**, **metricile (primare și număr de treceri)** și **demo pe 5 cazuri consecutive**. Fiecare slide de mai jos are în paranteză criteriul pe care îl acoperă.

> **Update important (5 decembrie 2026):** pe 2captcha, **YOLO11n + Qwen2.5-VL sunt pe drumul principal**. EfficientNet-B0 și CRNN+CTC sunt integrate și au rezultate foarte bune pe dataset, dar pe 2captcha stilul imaginilor diferă, deci acolo nu decid. Detalii în secțiunea **„Adevărul despre modelele antrenate”** de la final.

---

## Punctajul și unde îl luăm

| Criteriu | Pct | Slide |
|---|---|---|
| Model cu Visual Grounding | 3 | 5 |
| Soluție agentică (framework de acțiuni web) | 3 | 4, 6 |
| Operaționalizare Visual Grounding | 3 | 5 |
| Model pentru clasificare/detecție CAPTCHA | 3 | 7 |
| **Antrenare / fine-tuning** clasificare/detecție | **10** | 7, 8 |
| Extragere + preprocesare înainte de clasificator | 3 | 9 |
| Implementare model de clasificare/detecție | 3 | 7 |
| Orchestrator pe baza output-ului | 4 | 6 |
| Agenți pe subtipuri de CAPTCHA | 8 | 10 |
| **Curbe de învățare** (incluse și discutate) | **8** | 8 |
| **Treceri pe 2captcha** (4p × 8 tipuri) | **32** | 11 |
| Demo 5 cazuri consecutive pe site-ul organizatorilor | 5 | 13 (live) |
| Susținere + explicarea conceptelor | 15 | toată prezentarea |

---

## Slide 1 — Titlu
- Numele echipei, „Agent AI pentru CAPTCHA — Computer Use Agent”.
- O frază: *„Un agent care vede pagina, recunoaște tipul de provocare și o rezolvă cu modelul potrivit, local, pe orice site.”*

## Slide 2 — Problema
- ~60% din traficul web sunt boți/agenți; CAPTCHA-urile blochează agenții legitimi.
- Cerința: soluție **end-to-end**, **doar open-source/open-weights, rulate local**, fără API-uri cloud, fără hardcodare.

## Slide 3 — Etapele de dezvoltare *(cerut explicit: „material al etapelor de dezvoltare”)*
Cronologic, ce am făcut în cele 12 ore:
1. Arhitectură și contracte comune (interfețe între module, ca să lucrăm în paralel).
2. Browser + navigare prin visual grounding pe 2captcha.
3. Antrenare modele: YOLO (detecție widget), EfficientNet (clasificare), CRNN (OCR).
4. Solvere pe fiecare tip de CAPTCHA (8 tipuri).
5. Agent LLM care alege uneltele + verificare.
6. Refactorizare în **agent universal**: solvere pe *familii* de provocări, nu pe site-uri.
7. Adaptare pe site-ul organizatorilor (neal.fun).

## Slide 4 — Arhitectura *(soluție agentică, orchestrator)*
**Figura: `docs/prezentare/diagrama_workflow.png`**
Bucla unui run, în 5 pași:
1. **Vede** — Playwright face screenshot.
2. **Recunoaște** — Qwen2.5-VL citește instrucțiunea + YOLO11n + EfficientNet → *familia* provocării.
3. **Rezolvă** — capability-ul familiei, cu modelul lui.
4. **Acționează** — Playwright: click / scris / drag, doar pe coordonate.
5. **Verifică** — mesaj de succes sau pagina s-a schimbat → reia bucla sau gata.

Mesaj cheie: *„Creierul decide, ochii (modelele) văd, mâinile (Playwright) execută.”*

## Slide 5 — Visual Grounding *(3p identificare + 3p operaționalizare)*
- Model: **Qwen2.5-VL-3B**, rulat local prin **Ollama** (`qwen2.5vl:3b`).
- Ce face: primește screenshot + text („unde e butonul Check?”) → întoarce coordonate.
- Operaționalizare, cu cifre:
  - rezoluție 1176×840 (multiplu de 28): **9/9** elemente găsite corect; la 896×644 doar 6/9 → am păstrat-o pe cea mare;
  - pe tot ecranul confunda etichete similare („reCAPTCHA v3” vs „v3 Enterprise”); soluția: **grounding în doi pași** (găsește meniul → zoom → caută link-ul) → **8/8** link-uri corecte;
  - ~7 s / apel.
  - *Cifrele 9/9, 8/8 și ~7 s au fost măsurate pe backend-ul MLX anterior; pe Ollama sunt de revalidat.*
- **Figura:** `docs/prezentare/grounding_exemplu.png` (box-ul desenat de model).

## Slide 6 — Agentul și orchestratorul *(3p framework + 4p orchestrator)*
- **LangChain tool calling** + **qwen3-4b-instruct** local (Ollama), buclă ReAct scrisă de noi.
- Tool-uri: `open_demo_page`, `detect_captcha`, `classify_challenge`, `solve_captcha`, `click_element`, `type_text`, `read_text`, `check_result`.
- LLM-ul alege tool-ul pe baza output-ului detecției → *„orchestrator pe baza output-ului”*.
- Siguranțe: max 12 pași, 45 s / decizie, **succesul îl decide pagina, nu LLM-ul**, fallback pe un orchestrator fix în cod.
- O lecție de spus: varianta „qwen3:4b” gândea >1.500 de tokeni pe decizie (>100 s); am trecut pe varianta *instruct* → **0,8 s / decizie**.
- **Corectură importantă:** bucla universală `solve` e **deterministă** (`detect → familie → solver → verificare`), nu condusă de LLM. LLM-ul alege unelte doar în `run_2captcha`, cu `ORCH=llm`.

## Slide 7 — Modelele de clasificare/detecție *(3p identificare + 3p implementare + parte din 10p)*
**Figura: `docs/prezentare/modele.png`**
Clasificare pe **două niveluri**:

| Nivel | Model | Ce vede | Răspunde la |
|---|---|---|---|
| 1 | **YOLO11n** (fine-tunat de noi) | pagina întreagă | ce widget e și unde (8 clase) |
| 2 | **EfficientNet-B0** (fine-tunat de noi) | crop-ul provocării | ce puzzle e (18 clase + „other”) |

Plus OCR: **CRNN + CTC** (antrenat de noi) pentru text deformat.

**Pe 2captcha, doar YOLO decide tipul**; EfficientNet-B0 e integrat, dar e ultimul fallback și nu se ajunge la el pe paginile 2captcha. Valoarea lui e pe dataset.

## Slide 8 — Antrenare și curbe de învățare *(10p antrenare + 8p curbe — cele mai importante)*
Câte un grafic per model; **discutați-le, nu doar le arătați**.

**YOLO11n** — `yolo_curbe.png`, `yolo_confusion.png`
- Date: **360 screenshot-uri** de pe 2captcha, **etichetate automat din DOM** (doar la colectare; la inferență vede doar pixeli), 8 tipuri × 40 + 40 negative; split 312/48.
- Fine-tuning din COCO, 52 epoci (early stopping). **mAP@50 = 1.0, precision 0.99, recall 1.0** pe validare.
- De discutat onest: validarea vine din aceeași distribuție → cifra e optimistă; 5 alarme false pe paginile negative („text”). Live, pe 2captcha: încredere **0.96–0.98** pe toate tipurile.

**EfficientNet-B0** — `classifier_curbe.png`, `classifier_confusion.png`
- Date: dataset-ul oficial, 18 clase + o clasă sintetică „other” (pentru imagini necunoscute).
- Fine-tuning în 2 faze: 3 epoci doar head-ul, apoi 8 epoci tot modelul. Test accuracy **1.0**, macro-F1 **1.0**.
- Detaliu care contează: **padding la pătrat, nu resize** — cu padding, verificarea noastră a dat **72/72**.

**CRNN + CTC (OCR)** — `ocr_curbe.png`
- Date: dataset + **date sintetice în stilul real** (litere conturate, lungime variabilă), ~107k imagini.
- **97,2% potrivire exactă**, CER 0,005 pe test.
- Lecție: prima versiune dădea 0/5 pe 2captcha (stil diferit + lungime fixă 6); a doua, cu date sintetice și fără lungime fixă, citește corect imaginea originală (**W9H5K**), dar pe crop-ul din screenshot greșește (**WI5K**). Pe 2captcha, OCR-ul principal e Qwen-VL.

## Slide 9 — Extragere și preprocesare *(3p)*
Lanțul cerut de regulament („extragere și preprocesare **înainte** de inferența clasificatorului”):
**YOLO găsește widget-ul → crop → preprocesare → EfficientNet / OCR.**
Exemple concrete de preprocesare:
- **pad la pătrat** + normalizare ImageNet pentru clasificator;
- **izolare pe culoare** (canalul albastru) ca să scoatem liniile roșii de zgomot (nivelul „Wiggles” de pe neal.fun);
- **margine albă de 40 px** în jurul crop-ului — utilă pe imaginea originală; pe crop-ul din screenshot, CRNN citește „WI5K”, deci pe 2captcha readerul principal e Qwen-VL;
- grayscale, binarizare, morfologie (OpenCV).

## Slide 10 — Agenți pe subtipuri *(8p)*
**Figura: `docs/prezentare/familii.png`**
Nu un solver per site, ci **unul per familie de provocare**, care merge oriunde apare:

| Familie | Exemple | Model |
|---|---|---|
| Text deformat | Normal, MTCaptcha, neal Wiggles | Qwen-VL (fallback CRNN) |
| Grilă de imagini | reCAPTCHA v2, neal Stop Signs/Vegetables | YOLO11x-seg + CLIP |
| Căsuță | Turnstile, „I'm not a robot” | Qwen-VL grounding |
| Rotire | Rotate captcha, neal Rotation | CLIP + OpenCV |
| Click în ordine | Click captcha | OpenCV template matching |
| Fără provocare | reCAPTCHA v3 | doar butonul |

## Slide 11 — Rezultate pe 2captcha *(32p — cel mai mare punctaj)*
Măsurat pe backend-ul MLX anterior, câte 5 încercări pe tip (de revalidat pe Ollama):

| Tip | Treceri |
|---|---|
| reCAPTCHA v3 | 5/5 |
| Normal | 5/5 |
| Text | 5/5 |
| Rotate | 5/5 |
| Click | 5/5 |
| Cloudflare Turnstile | 5/5 |
| MTCaptcha | 4/5 |
| reCAPTCHA v2 | ~3/5 |

- **Rulare completă cu agentul LLM: 7/7 tipuri la rând, în ~7 minute** (log: `docs/prezentare/run_2captcha_7din7.log`).
- reCAPTCHA v2 e cel mai greu: Google cere 5–9 grile la rând, 3–4,5 min / încercare.
- **8 / 8 tipuri au solver funcțional.**

## Slide 12 — Robustețe: site-ul organizatorilor (neal.fun „I'm Not a Robot”)
- Agentul universal pornește cu o comandă: `python -m scripts.solve <url>`.
- Validat pe 2captcha fără nicio logică specifică site-ului (măsurat pe backend-ul MLX): a recunoscut familia și a trecut **5 din 7** tipuri dintr-o singură încercare (Normal, reCAPTCHA v3, Turnstile, Rotate, Click ✓). MTCaptcha a ratat (eroare OCR), iar Text Captcha a picat pentru că e o *întrebare* („ce zi e azi?”), nu text deformat — agentul universal nu are încă o familie „întrebare-răspuns”; comanda dedicată `run_2captcha` o rezolvă 5/5.
- Nivelurile văzute se mapează pe familiile noastre:
  1. Checkbox → căsuță
  2. Stop Signs → grilă (YOLO găsește stop sign cu **0.97**)
  3. Wiggles → text (preprocesare pe culoare)
  4. Vegetables → grilă (CLIP: **8/9** pătrate corecte)
  5. Rotation → rotire (cel mai greu)
- **Spuneți onest:** site-ul are o poartă Cloudflare reală la intrare. N-am construit evitarea detecției de bot (ar fi ocolirea unei protecții puse intenționat); poarta o trece omul, apoi agentul rezolvă provocările.

## Slide 13 — DEMO LIVE *(5p — 5 cazuri consecutive)*
Planificați **2–3 minute**. Ordinea recomandată:
1. **2captcha (sigur):** `ORCH=llm KEEP_OPEN=1 python -m scripts.run_2captcha` — browserul vizibil, terminalul arată fiecare decizie a agentului.
2. **Site-ul organizatorilor:** `python -m scripts.solve https://neal.fun/not-a-robot/` → treceți poarta, Enter, agentul joacă nivelurile.
- **Rulați o dată înainte de prezentare** (primul apel Qwen-VL încarcă modelul ~25 s; GPU-ul trebuie să fie liber).
- Plan B dacă pică live: înregistrare video de rezervă + log-ul din `run_2captcha_7din7.log`.

## Slide 14 — Limitări și ce urmează
Juriul apreciază analiza onestă mai mult decât cifre umflate:
- Pe 2captcha unele imagini sunt **statice** (Normal, Click, Rotate) → 5/5 = aceeași imagine de 5 ori.
- YOLO e specializat pe layout-ul 2captcha; generalizarea vine din clasificator + detecția pe familii.
- Qwen-VL 3B slab pe fonturi foarte deformate (neal Wiggles).
- Următorul pas: mai multe date negative pentru YOLO, fine-tune CLIP pentru rotire, OCR antrenat pe mai multe stiluri.

---

## Ce să știe vorbitorii (15p — întrebări)
Fiecare să poată explica, fără să citească:
- **De ce două niveluri de clasificare?** YOLO vede pagina (unde și ce widget), EfficientNet vede crop-ul (ce puzzle) — întrebări diferite.
- **De ce Qwen și YOLO, nu doar unul?** YOLO e rapid (~50 ms) dar știe doar 8 clase; Qwen găsește orice element descris în cuvinte, dar e lent (~7 s, măsurat pe MLX; de revalidat pe Ollama).
- **Ce e hardcodat?** Niciun răspuns. Răspunsurile vin din modele; doar navigarea pe cele 8 pagini 2captcha e configurată (cerută de regulament).
- **De ce LLM-ul nu decide succesul?** LLM-ul poate „crede” că a reușit; verificarea se face pe pagina reală.
- **E ceva în cloud?** Nu. Totul local: Qwen-VL (Ollama), qwen3 (Ollama), CLIP, YOLO, OpenCV — toate open-weights / open-source.

## Atenție la regulament
- Regulamentul cere AI folosit **asistiv**. Prezentați munca ca a echipei și asigurați-vă că fiecare **înțelege și poate explica** ce a făcut.
- La predare: **arhivă cu numele echipei** (cod + prezentare + resurse). Weights-urile (`weights/`) nu sunt în git — includeți-le separat sau dați instrucțiunile de descărcare.

---

## Adevărul despre modelele antrenate (pentru Q&A)

### Trei modele antrenate de noi

**YOLO11n (detector + tip)** — folosit.
- Pe screenshot găsește widget-ul CAPTCHA și spune ce tip e, din 8.
- În `run_2captcha` rulează la fiecare tip și decide ce solver se cheamă; a detectat corect toate tipurile, cu încredere **0,96–0,98**.
- În agentul universal e plasă de siguranță: familia o decide întâi Qwen, citind instrucțiunea; YOLO intră când instrucțiunea lipsește. La reCAPTCHA v3, familia a venit din YOLO.
- Onest: validarea cu **mAP 1.0** e optimistă, pentru că datele de validare vin din aceleași pagini ca antrenarea.

**EfficientNet-B0 (clasificator)** — integrat, dar **nu decide nimic pe 2captcha**.
- Recunoaște tipul de puzzle din dataset: **18 clase + „other”**.
- În `run_2captcha` e un tool opțional (`classify_challenge`), iar în rulările agentului LLM nu a fost apelat niciodată.
- În agentul universal e ultima variantă din detecție, folosită doar dacă e sigur (peste 0,6). Pe paginile 2captcha nu se ajunge la el.
- Pe crop-uri reale greșește cu încredere mare: widget-ul Turnstile a fost clasificat **„distorted_word” cu 0,998**.
- Rezultate pe dataset, reale: **test accuracy 1.0, macro-F1 1.0, 72/72** la verificare, plus curbele de învățare. Valoarea lui e pe puzzle-urile de tip dataset, adică pe site-ul organizatorilor, nu pe 2captcha.

**CRNN + CTC (OCR)** — integrat, dar practic **nu contribuie pe 2captcha**.
- Pe 2captcha munca o face Qwen: la Normal, Qwen e prima încercare și reușește din prima; la MTCaptcha, CRNN e folosit doar dacă Qwen lipsește, adică niciodată în rulările noastre.
- Stilul diferă de dataset. Prima versiune a dat 0/5 pe Normal și 0/12 pe MTCaptcha. Versiunea nouă citește corect imaginea originală (**W9H5K**), dar pe crop-ul din screenshot greșește (**WI5K**).
- Rezultate pe dataset, reale: **97,2% potrivire exactă, CER 0,005, 47/50** pe exemple, plus curbele.

### Modele gata antrenate (open-weights, locale)

| Model | Rol |
|---|---|
| Qwen2.5-VL-3B (Ollama) | cel mai folosit: navigare (8/8 măsurat pe MLX), găsirea butoanelor, OCR pe Normal și MTCaptcha, citirea instrucțiunilor |
| CLIP ViT-L/14 | Rotate (alege unghiul) și grilele reCAPTCHA v2 cu obiecte care nu sunt în COCO |
| YOLO11x-seg | grilele reCAPTCHA v2 cu obiecte COCO (mașini, biciclete, stop sign) |
| qwen3-4b-instruct | răspunde la Text Captcha și, în `run_2captcha` cu `ORCH=llm`, alege uneltele |
| OpenCV | Click captcha (potrivire iconițe), discul la Rotate, preprocesare |
| Playwright | toate acțiunile: screenshot, click, scris |

### Încă un adevăr

Agentul universal (`solve`) **nu e condus de LLM**: bucla lui e cod determinist (`detect → familie → solver → verificare`). LLM-ul care alege uneltele e în `run_2captcha` cu `ORCH=llm`.

### Cum se prezintă onest

„Am antrenat trei modele. YOLO e pe drumul principal și decide tipul. Clasificatorul și OCR-ul sunt integrate și au rezultate foarte bune pe dataset, dar pe 2captcha stilul imaginilor diferă, așa că acolo munca o face Qwen-VL zero-shot. Valoarea lor e pe puzzle-urile de tip dataset.”

Rezultatele pe dataset pot fi raportate fără probleme: sunt măsurate, iar criteriile de punctaj cer antrenare și curbe, pe care le avem pentru toate trei.
