# Real-crop eval fixtures (test-only)

Acest director conține **doar** crop-uri publice reale și etichete pentru
evaluarea clasificatorului. Nu conține weights și nu se folosește la antrenare.
Toate fixturele sunt **TEST ONLY**.

## Semantic vs OOD

- `labels.csv` — etichetare **semantică**, n=2:
  Normal 2captcha = `classic_character`, Click = `unknown`.
- `labels_ood.csv` — etichetare **OOD**, n=6: **toate** crop-urile au
  `class_key=unknown` (Normal este OOD conform notei, nu „accepted classic”).
- `hashes.sha256` — SHA-256 pentru toate imaginile, pentru verificare manuală și
  tooling extern. `training/data/other.py` respinge directorul `data/real_eval`
  și copiile byte-identice când sunt folosite ca `other`; builder-ul de manifest
  nu citește acest fișier și nu exclude automat fixture-urile din rândurile
  CAPTCHA. Nu adăuga aceste crop-uri în manifestul de antrenare.

Nu amesteca cele două semantici: `labels.csv` răspunde la „ce tip este?”, iar
`labels_ood.csv` la „trebuie respins?”.

## Comparație v2/v3/v4/v5 (development smoke)

Cifrele din `holdout_selective` au **supporturi diferite** pentru `other`:
v2/v3 150 synthetic, v4 130 real test, v5 280 real+synthetic. Known support este
5400 în toate. De aceea metricile nu se compară 1:1; `other reject` se citește
împreună cu supportul.

| Checkpoint | Raw acc. | Decision acc. | Known accept | Selective acc. | Other reject | Other support | OOD reject (n=6) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| v2 | `0.976216` | `0.954054` | `0.956296` | `0.999419` | `0.893333` | 150 synthetic | 3/6 |
| v3 | `0.988649` | `0.978018` | `0.98` | `0.999244` | `0.933333` | 150 synthetic | 2/6 |
| v4 | `0.973599` | `0.807233` | `0.803704` | `0.999770` | `0.961538` | 130 real test | 5/6 |
| v5 | `0.957570` | `0.934507` | `0.937037` | `0.997431` | `0.932143` | 280 real+synthetic | 2/6 |

- **v3** = high-recall; **v4** = high-rejection; **v5** = compromis cu cel mai
  mare support `other`.
- Real OOD **n=6** a fost folosit în iterarea modelelor: este development
  smoke, **NU** benchmark independent.
- Recomandare: **niciun checkpoint nu este promovat default**. v3 rămâne
  high-recall, v4 high-rejection, baseline-ul este păstrat.
- Weights și `other_real` nu sunt în PR.

## Fixture-uri (n=6 OOD)

| Fișier | Sursă publică | Dimensiune | SHA-256 | Rol |
| --- | --- | ---: | --- | --- |
| `normal_2captcha_w9h5k.jpg` | `https://2captcha.com/demo/normal` (asset `captcha-rn1S3orp.jpg`) | 250×50 | `6caf19a1fe96bf760e3201b2a373f026539e6349e37dc3da159e7fd9af26dac1` | Normal, text `W9H5K`; semantic `classic_character`, OOD `unknown` |
| `unknown_2captcha_click_example.jpg` | `https://2captcha.com/demo/clickcaptcha` (asset `captcha-Cb9ne9VT.jpg`) | 200×230 | `bab9839243b39c089b82933d72c782bbd38d9fc3af8ccc13ab44d3745953f34e` | Click Captcha generic; OOD `unknown` |
| `public_cloudflare_turnstile_widget.png` | `https://2captcha.com/demo/cloudflare-turnstile` | 300×135 | `26cea09e461f4a717ba69a4bf9a37f90fddf7d07075249ef8068c64802e29eca` | Cloudflare Turnstile widget; OOD `unknown` |
| `public_geetest_widget.png` | `https://2captcha.com/demo/geetest` | 300×114 | `2ee8fc0e8de51c42dfe26b7dee1bef44d864ed99dcbdc28c02dccc7cd3ee77ea` | GeeTest widget; OOD `unknown` |
| `public_mtcaptcha_widget.png` | `https://2captcha.com/demo/mtcaptcha` | 300×176 | `0d6309fd832d4165b0cc5dd3fa92ba0e241d4e96f544de82b50a592f0a9ca8bd` | MTCaptcha widget; OOD `unknown` |
| `public_recaptcha_v2_widget.png` | `https://2captcha.com/demo/recaptcha-v2` | 304×78 | `162de699834c22f58186df165d8a589977e8232f9f2559d84fa7d39febbcba1e` | reCAPTCHA v2 widget; OOD `unknown` |

Widgeturile Cloudflare/GeeTest/MTCaptcha/reCAPTCHA au fost capturate cu
Playwright (headless Chromium), ca element screenshot pe
`div[class*="_captchaWidgetContainer_"]`. Captura KeyCAPTCHA a ieșit albă și a
fost exclusă. Nu au fost inventate etichete semantice pentru widgeturile OOD.

## Invariant

Captura Normal 2captcha este mereu `W9H5K`. Este **test-only** și nu trebuie
copiată niciodată în `dataset/`, în `training/data/manifest.csv` sau într-un run
de antrenare. Folosește-o doar cu `scripts/eval_classifier_real.py`.

`.gitignore` ignoră conținutul din `data/`, cu excepția `data/real_eval/`, care
este versionat explicit. Nu este nevoie de `git add -f` pentru aceste
fixture-uri.

## Limitări

n=6 OOD și n=2 semantic sunt **smoke**, iar OOD-ul a fost folosit în iterarea
modelelor; nu este benchmark independent. Widgeturile publice se pot schimba,
capturile sunt din pagini demo, iar pragurile sunt alese doar pe split-ul de
calibrare (validarea este doar pentru early stopping), nu pe acest set.
Supporturile `other` diferă între v2/v3 (150 synthetic), v4 (130 real test) și
v5 (280 real+synthetic), deci comparațiile trebuie făcute cu supportul corect. Nu cita aceste rezultate ca accuracy de producție.
