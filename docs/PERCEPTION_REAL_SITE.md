# Perception pe site-uri reale: ce am găsit și ce trebuie schimbat

Pentru: echipa care lucrează la clasificator și OCR.
Context: am integrat modelele voastre în agent și le-am testat pe `2captcha.com/demo`.

## Pe scurt

| Model | Pe dataset | Pe 2captcha (real) | Ce trebuie |
|---|---|---|---|
| Clasificator EfficientNet-B0 | ✅ 90/90 | ❌ vede orice text-CAPTCHA drept `classic_character` | prag de încredere + test pe crop-uri reale |
| OCR CRNN | ✅ 46/50 pe `examples/` | ❌ 0/5 | date în stilul real + lungime variabilă |
| Detector YOLO (`perception/detector.py`) | – | ✅ după fix | deja reparat, vezi mai jos |

Agentul trece acum Normal Captcha cu **Qwen-VL** ca OCR, iar CRNN-ul vostru e doar a doua încercare. Scopul e ca modelele voastre să fie prima alegere și pe imagini reale.

---

## 1. Detector: bug reparat (de știut)

`YoloDetector.detect()` trimitea `np.asarray(img.convert("RGB"))`. **Ultralytics tratează array-urile numpy ca BGR**, deci roșu și albastru ajungeau inversate. Încrederea scădea de la 0.98 la 0.53.

Fix (deja în `main`): se trimite imaginea PIL direct, `source=img.convert("RGB")`.

Regulă generală: **cu Ultralytics și OpenCV, numpy = BGR.** Trimiteți PIL sau inversați canalele explicit.

## 2. Clasificator

**Preprocesarea e corectă.** `ResizePad` (pad la pătrat) dă 90/90; un resize simplu ar da doar 83/90. Nu o schimbați.

**Problema pe site-uri reale:** modelul cunoaște doar cele 18 clase din dataset, așa că orice imagine primește una dintre ele, chiar și cu încredere mare. Crop-ul Normal de pe 2captcha (litere roșii conturate) iese `classic_character` cu încredere > 0.9, deși stilul e complet diferit.

Ce cerem:
1. **Clasă sau prag pentru „necunoscut”.** De exemplu, `predict()` întoarce `"unknown"` când încrederea < un prag ales pe validare. Mai bine: antrenați cu o clasă `other` din imagini care nu sunt CAPTCHA (screenshot-uri de pagini, butoane, iconițe).
2. **Testați pe crop-uri reale** (secțiunea 5), nu doar pe split-ul din dataset. Accuracy 1.0 pe test vine din aceeași distribuție ca antrenarea.

## 3. OCR (CRNN)

**De ce dă 0/5 pe 2captcha:**

| | Dataset (`classic character`) | 2captcha Normal |
|---|---|---|
| Culoare | albastru-gri, plin | roșu închis, **doar conturul literei** |
| Fundal | deschis, linii subțiri | alb cu puncte colorate |
| Lungime | **mereu 6** | **5** (`W9H5K`) |
| Rezultat CRNN | ✅ | `ITwwww` (6 caractere, greșit) |

Două cauze:
1. **Domain gap:** modelul n-a văzut niciodată litere conturate.
2. **Lungime fixă:** `aux_length: 6` în `ocr_meta.json` împinge modelul spre exact 6 caractere.

**⚠️ Nu antrenați pe imaginea de pe 2captcha.** E **mereu aceeași imagine** (`/dist/web/assets/captcha-rn1S3orp.jpg`, am verificat la 8 încărcări). Un model antrenat pe ea ar învăța răspunsul pe de rost, ceea ce e hardcodare, interzisă de regulament.

Ce cerem:
1. **Date sintetice în stilul real**, generate cu PIL:
   - fonturi bold cu contur (`ImageDraw.text(..., stroke_width=2, fill=alb, stroke_fill=culoare)`), culori variate (roșu, albastru, negru);
   - fundal alb sau deschis cu puncte și linii colorate, ușoară rotație sau warp per caracter;
   - **lungime variabilă 4–7**, aleator din charset-ul vostru.
   - Amestecați-le cu dataset-ul (de ex. 50/50), ca să nu pierdeți performanța pe stilul vechi.
2. **Scoateți constrângerea de lungime fixă** (capul auxiliar de lungime 6 sau ponderea lui). CTC suportă natural lungimi variabile.
3. **Augmentări:** inversare de culoare, grayscale aleator, contrast, mic blur. Pentru modelul cu Qwen, cea mai mare diferență a făcut-o o **margine albă de ~40px** în jurul crop-ului; merită încercat și la voi ca augmentare sau ca padding la inferență.
4. **MTCaptcha** e tot text distorsionat, dar **imaginile chiar variază** la fiecare încărcare. Când avem solverul, vă putem colecta crop-uri reale de acolo pentru evaluare.

## 4. Contractul (nu se schimbă)

```python
from perception.classifier import classify
classify(crop) -> {"class_key": str, "confidence": float, "captcha_type": CaptchaType, "scores": {...}}

from perception.ocr import OCR
OCR("weights/ocr.pt").read(crop) -> str
```

- Preprocesarea rămâne **în interiorul** funcțiilor, pentru că doar voi știți cu ce ați antrenat.
- Agentul trimite **crop-ul exact al imaginii CAPTCHA** (PIL, RGB), fără margini de pagină, la rezoluția ecranului (de ex. 250×50 la Normal).
- Weights noi: aceleași nume în `weights/` (`classifier.pt`, `class_map.json`, `ocr.pt`, `ocr_meta.json`, `ocr_chars.json`) și le trimiteți separat, pentru că `weights/` nu e în git.

## 5. Cum testați pe cazuri reale

**OCR pe pagina Normal, cu trimiterea răspunsului** (pagina spune dacă e corect):

```python
import io
from PIL import Image
from browser.session import Browser
from perception.ocr import OCR
from agent import verifier

ocr = OCR("weights/ocr.pt")
with Browser(headless=True) as b:
    b.goto("https://2captcha.com/demo/normal")
    el = b.page.locator("img[class*='_captchaImage_']").first      # DOM doar în test, nu în agent
    crop = Image.open(io.BytesIO(el.screenshot())).convert("RGB")
    text = ocr.read(crop)
    b.page.locator("#simple-captcha-field").fill(text)
    b.page.get_by_role("button", name="Check").click(); b.wait(1.5)
    print(repr(text), verifier.check(b))   # True = acceptat
```

Răspunsul corect pentru imaginea de acolo e `W9H5K`. Folosiți-l **doar ca test**, niciodată la antrenare.

**Agentul complet pe Normal:**
```bash
HEADLESS=1 python -m scripts.run_2captcha normal
tail -1 runs/attempts.jsonl     # "answer": "W9H5K (qwen)" sau "(crnn)"
```

**Criteriu de gata:** OCR-ul vostru citește `W9H5K` corect, rămâne ≥ 90% pe testul din dataset și nu a văzut imaginea 2captcha la antrenare.
