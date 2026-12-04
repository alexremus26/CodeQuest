# Evaluarea clasificatorului pe crop-uri reale (eval-only)

Acest document descrie `scripts/eval_classifier_real.py`, unelul care măsoară
clasificatorul de tipuri CAPTCHA pe **crop-uri reale, separate de dataset-ul de
antrenare**. Scriptul nu antrenează, nu modifică weights și nu scrie în
`training/`.

> **Regulă absolută:** crop-ul public 2captcha „Normal” este mereu textul
> `W9H5K`. Este folosit **doar pentru test** și nu trebuie copiat niciodată în
> `dataset/`, în `training/data/manifest.csv` sau într-un run de antrenare.

## De ce un eval separat?

Split-ul `test` din `training/data/manifest.csv` este din aceeași distribuție
cu antrenarea. Acolo un accuracy mare spune că modelul a memorat bine dataset-ul,
nu că generalizează pe captcha-uri reale. Evaluarea de aici folosește crop-uri
capturate separat (pagini publice, screenshot-uri proprii) și poate include
negative `unknown` — tipuri care nu fac parte din cele 18 clase.

## Semantic vs OOD

Există două semanticuri, intenționat separate:

- **semantic** (`data/real_eval/labels.csv`, n=2): Normal 2captcha =
  `classic_character`, Click = `unknown`. Răspunde la „ce tip de CAPTCHA este?”.
- **OOD** (`data/real_eval/labels_ood.csv`, n=6): **toate** crop-urile au
  `class_key=unknown`. Răspunde notei inițiale: Normal 2captcha este considerat
  OOD și trebuie respins, nu acceptat ca `classic_character`.

Nu amesteca fișierele. `labels.csv` rămâne neschimbat; pentru evaluarea
unknown rejection/acceptance se folosește `labels_ood.csv`. Nu prezenta
respingerea unui text real ca „eroare semantică” când profilul evaluat este
intenționat OOD.

`data/real_eval/hashes.sha256` conține hash-urile tuturor fixturelor, pentru
verificare manuală și tooling extern. `training/data/other.py` respinge
directorul `data/real_eval` și copiile byte-identice când sunt folosite ca
`other`; builder-ul de manifest nu citește acest fișier și nu exclude automat
fixture-urile din rândurile CAPTCHA. Nu adăuga aceste crop-uri în manifestul de
antrenare.

## Formatul datelor

Directorul de crop-uri poate arăta așa:

```text
data/real_eval/
├── labels.csv          # semantic, n=2
├── labels_ood.csv      # OOD, n=6; toate unknown
├── hashes.sha256       # verificare manuală / tooling extern
├── normal_2captcha_w9h5k.jpg
├── unknown_2captcha_click_example.jpg
├── public_cloudflare_turnstile_widget.png
├── public_geetest_widget.png
├── public_mtcaptcha_widget.png
└── public_recaptcha_v2_widget.png
```

`labels.csv` (semantic) are header și cel puțin coloanele `image` și
`class_key`:

```csv
image,class_key,notes,source
normal_2captcha_w9h5k.jpg,classic_character,"Normal demo, W9H5K; test only",https://2captcha.com/...
unknown_ui.png,unknown,"tip care nu e în cele 18 clase",...
```

`labels_ood.csv` folosește același format, dar toate cele 6 crop-uri sunt
`unknown` (Normal, Click, Cloudflare Turnstile, GeeTest, MTCaptcha, reCAPTCHA
v2).

```csv
image,class_key,notes,source
normal_2captcha_w9h5k.jpg,unknown,"Normal demo; OOD; test only",https://2captcha.com/demo/normal
unknown_2captcha_click_example.jpg,unknown,"Click demo; OOD",https://2captcha.com/demo/clickcaptcha
public_cloudflare_turnstile_widget.png,unknown,"Turnstile widget; OOD",https://2captcha.com/demo/cloudflare-turnstile
```

Sunt acceptate și:

- JSON ca dicționar: `{"normal_2captcha_w9h5k.jpg": "classic_character", "unknown_ui.png": "unknown"}`
- JSON ca listă de obiecte: `[{"image": "...", "class_key": "...", "notes": "..."}]`
- JSONL / NDJSON, câte un obiect pe linie.
- TSV / CSV cu separator `,`, `;` sau tab.

Etichete considerate `unknown` (adică „nu e o clasă cunoscută”):
`unknown`, `__unknown__`, `not_a_class`, `none`, `null`, `n/a`, `na`, `?`, `-`,
`other` sau câmp gol. Pentru crop-urile cunoscute, eticheta trebuie să existe în
`weights/class_map.json`; altfel scriptul semnalează typo-ul (se poate forța cu
`--allow-unknown-classes`, dar nu e recomandat).

Imaginile pot fi relative la directorul de crop-uri sau la directorul
fișierului de etichete. Extensii acceptate: `.png`, `.jpg`, `.jpeg`, `.webp`,
`.bmp`.

Fixture-urile incluse în `data/real_eval/` sunt:

- `normal_2captcha_w9h5k.jpg` — Normal public, text `W9H5K`; semantic
  `classic_character`, OOD `unknown`;
- `unknown_2captcha_click_example.jpg` — Click Captcha public; OOD `unknown`;
- `public_cloudflare_turnstile_widget.png` — widget public Cloudflare
  Turnstile; OOD `unknown`;
- `public_geetest_widget.png` — widget public GeeTest; OOD `unknown`;
- `public_mtcaptcha_widget.png` — widget public MTCaptcha; OOD `unknown`;
- `public_recaptcha_v2_widget.png` — widget public reCAPTCHA v2; OOD `unknown`.

Capturile noi au fost făcute cu Playwright/Chromium pe paginile demo 2captcha,
ca element screenshot pe `div[class*="_captchaWidgetContainer_"]`. Captura
KeyCAPTCHA a ieșit albă și a fost exclusă. Detalii, dimensiuni și SHA-256 în
`data/real_eval/README.md` și `data/real_eval/hashes.sha256`.

## Rulare

Din rădăcina repo-ului:

```bash
.venv/bin/python scripts/eval_classifier_real.py \
    --crops data/real_eval \
    --labels data/real_eval/labels.csv \
    --out-dir runs/real_eval \
    --threshold 0.5
```

Opțiuni utile:

| Opțiune | Sens |
| --- | --- |
| `--threshold 0.5` | pragul de încredere aplicat o singură dată |
| `--thresholds 0.2,...,0.9` | sweep de praguri în raport |
| `--size N` | override explicit; implicit `input_size` din checkpoint/model_meta |
| `--limit N` | doar primele N crop-uri |
| `--continue-on-error` | un crop corupt nu oprește tot eval-ul |
| `--save-scores` | adaugă toate scorurile softmax în CSV |
| `--print-json` | afișează metricile și în JSON pe stdout |
| `--allow-training-paths` | dezactivează guardrail-ul anti-dataset (nu recomandat) |

Implicit, scriptul refuză să ruleze dacă `--crops` sau `--labels` se află sub
`dataset/` sau `training/data/`. Scopul este să nu raportezi din greșeală
metrici pe date de antrenare.

## Comparație v2/v3/v4/v5 (development smoke, nu benchmark)

Cifrele de mai jos sunt din `holdout_selective`. **Supporturile diferă**:
v2/v3 au 150 `other` synthetic, v4 are 130 `other` real test, iar v5 are 280
`other` real+synthetic. Known support este 5400 în toate rândurile. De aceea
raw accuracy, decision accuracy, known accept și selective accuracy nu se
compară 1:1 între modele; `other reject` se citește împreună cu supportul.

| Checkpoint | Raw acc. | Decision acc. | Known accept | Selective acc. | Other reject | Other support | OOD reject (n=6) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| v2 | `0.976216` | `0.954054` | `0.956296` | `0.999419` | `0.893333` | 150 synthetic | 3/6 |
| v3 | `0.988649` | `0.978018` | `0.98` | `0.999244` | `0.933333` | 150 synthetic | 2/6 |
| v4 | `0.973599` | `0.807233` | `0.803704` | `0.999770` | `0.961538` | 130 real test | 5/6 |
| v5 | `0.957570` | `0.934507` | `0.937037` | `0.997431` | `0.932143` | 280 real+synthetic | 2/6 |

Interpretare:

- **v3** este varianta **high-recall** (known accept `0.98`, dar other reject
  `0.933333`).
- **v4** este varianta **high-rejection** (other reject `0.961538`, dar known
  accept scade la `0.803704`; supportul `other` este 130 real test).
- **v5** are cel mai mare support `other` (280 real+synthetic) și un compromis
  între v3 și v4.
- **Real OOD n=6 a fost folosit în iterarea modelelor**: este development smoke,
  **NU** benchmark independent. Nu promova un checkpoint pe baza lui.

Recomandare: **niciun checkpoint nu este promovat ca default**. v3 rămâne
candidatul high-recall, v4 candidatul high-rejection, iar baseline-ul este
păstrat. Weights și `other_real` nu sunt în PR.

Rulări: `runs/unknown_v{2,3,4,5}/holdout_selective/` și
`runs/real_eval_unknown_v{2,3,4,5}_ood/`. Nu cita aceste numere ca
accuracy/macro-F1 de producție.

## Ce metrici calculează

Evaluatorul cere `scores` brute de la `predict` single, calculează **raw
argmax** și **raw max-softmax** din ele, apoi aplică pragul CLI **exact o dată**
pe raw. Clasificatorul este inițializat cu `unknown_threshold=0.0`, ca pragul
lui intern de confidence să nu mai taie predicțiile înainte de evaluare. Argmax
`other` rămâne respingere prin regula `MODEL_ABSTAIN_KEYS`, indiferent de prag.
Astfel sweep-ul de praguri variază real accept/reject, iar raw top-1 nu mai este
contaminat de decizia internă a modelului.

`predictions.csv` păstrează `predicted`/`confidence` ca raw și adaugă
`model_class_key`/`model_confidence` doar pentru diagnostic (ce a întors
clasificatorul după regula lui).

`summary.json` separă explicit provenance-ul:

- `checkpoint_unknown_threshold` — pragul original din checkpoint/model_meta
  (v3: `0.8882136940956116`);
- `checkpoint_threshold_source` — de unde a fost citit;
- `evaluator_override_threshold` — `0.0`, doar override-ul evaluatorului pentru
  a dezactiva tăierea internă; **nu** este pragul checkpointului;
- `applied_threshold` / `threshold` — pragul CLI aplicat exact o dată.

`--size` are default `None`: evaluatorul folosește `input_size` din
checkpoint/model_meta, iar un `--size` explicit este singurul override. Summary
raportează separat `checkpoint_input_size`, sursa lui
(`checkpoint_input_size_source`), `size` efectiv și `size_override`.

| Metrică | Definiție |
| --- | --- |
| `raw_top1_accuracy` | raw argmax corect / crop-uri cunoscute (independent de prag) |
| `known_top1_accuracy` | alias păstrat pentru compatibilitate pentru raw top-1 |
| `selective_accuracy` | corecte / crop-uri cunoscute **acceptate** |
| `known_acceptance_rate` | crop-uri cunoscute acceptate / total cunoscute (coverage) |
| `unknown_rejection_rate` | crop-uri `unknown` respinse / total `unknown` |
| `unknown_acceptance_rate` | crop-uri `unknown` acceptate / total `unknown` |
| `unknown_false_accepts` | numărul de `unknown` acceptate (false accepts) |
| `decision_accuracy` | (cunoscute corecte acceptate + `unknown` respinse) / toate crop-urile valide |
| `macro_f1` | media F1 pe uniunea claselor expected/predicted din crop-urile cunoscute |
| `macro_f1_supported` | media F1 doar pe clasele care apar în expected |
| `balanced_accuracy` | media recall pe clasele care apar în expected |
| confidence stats | mean/median/p10/p90/min/max, pe total și pe subseturi |

`macro_f1` este `n/a` dacă nu există crop-uri cunoscute. Cu o singură clasă,
macro-F1 este trivial (0 sau 1); nu îl cita ca benchmark fără un set divers.
`unknown_rejection_rate` este `n/a` dacă nu ai niciun crop `unknown`.

## Output

`--out-dir` primește trei fișiere:

- `predictions.csv` — o linie per crop: expected, predicted, confidence,
  accepted, correct, top3, note, error;
- `summary.json` — config, counts, metrics, per-class, confidence,
  threshold sweep, false accepts, misclassified known;
- `report.md` — raport Markdown lizibil, cu tabele și avertismentul test-only.

CSV-ul și JSON-ul sunt sursa de adevăr pentru analiză; raportul e pentru citit
rapid. Metricile raportate sunt **doar** cele calculate din predicțiile acestui
run. Scriptul nu copiază `weights/model_meta.json` și nu inventează rezultate ale
checkpointului.

## Captura crop-ului real Normal (doar test)

Există două moduri, ambele testează pagina publică 2captcha. Niciunul nu face
parte din agent și nu introduce DOM în `agent/` sau `perception/`.

### 1. Descărcare directă (fără browser)

```bash
.venv/bin/python scripts/eval_classifier_real.py \
    --download-normal data/real_eval
```

Scriptul descarcă pagina `https://2captcha.com/demo/normal`, extrage URL-ul
imaginii cu `alt="normal captcha example"`, salvează crop-ul ca
`normal_2captcha_w9h5k.jpg` și adaugă/actualizează `labels.csv` cu eticheta
`classic_character`. Nu are nevoie de Playwright.

### 2. Captură Playwright/DOM (opțional)

Dacă vrei un crop real din DOM (cu selectorul actual al paginii):

```bash
.venv/bin/pip install playwright
.venv/bin/playwright install chromium   # browser mare; doar dacă e necesar

.venv/bin/python scripts/eval_classifier_real.py \
    --capture-normal data/real_eval \
    --selector 'img[alt="normal captcha example"]'
```

Captura este un element screenshot, salvat ca
`normal_2captcha_playwright.png`, cu aceeași etichetă și notă test-only.
Selectorul se poate schimba când se modifică pagina demo; verifică-l în
DevTools. Dacă browserul nu e instalat, scriptul explică ce lipsește și iese cu
cod 2.

**Important:** Playwright/DOM este doar un instrument de test pentru captură.
Agentul rămâne pe pixeli + coordonate; nu importa `browser/session.py` sau
selectori DOM în logica de clasificare.

## Reguli anti-leak

1. `data/real_eval/` este test-only. Nu copia fișierele în `dataset/`.
2. Nu adăuga `normal_2captcha_w9h5k.jpg` în `training/data/manifest.csv`.
3. Nu rula antrenare cu `--root data/real_eval` sau cu crop-uri din el.
4. Nu pune weights în `data/real_eval/`; directorul conține doar crop-uri și
   etichete.
5. Când raportezi rezultate, spune clar că sunt pe crop-uri reale separate, nu
   pe split-ul `test` din dataset.

`.gitignore` ignoră conținutul din `data/`, cu excepția `data/real_eval/`, care
este versionat explicit. Nu este nevoie de `git add -f` pentru aceste
fixture-uri.

## Teste

Testele folosesc un clasificator stub, fără torch și fără weights:

```bash
.venv/bin/python -m pytest tests/test_eval_classifier_real.py -q
```

Ele verifică parserul de etichete, metricile (inclusiv comparația macro-F1 cu
scikit-learn când este disponibil), pragurile, unknown rejection/acceptance,
output-urile și guardrail-ul anti-dataset. Nu raportează și nu inventează
metrici ale checkpointului.
