# perception/ — ghid rapid

Aici transformi un screenshot în ceva util pentru agent:

```text
screenshot → crop → preprocess → classifier / detector / OCR
```

## Module

| Fișier | Ce face |
|---|---|
| `extractor.py` | decupează un `BBox` din screenshot |
| `preprocessing.py` | grayscale, median, Otsu, erode/dilate, deskew |
| `classifier.py` | EfficientNet-B0 → tipul de challenge (18 clase) |
| `detector.py` | YOLO11n → widget-uri CAPTCHA pe pagină |
| `ocr.py` | TrOCR → textul din CAPTCHA |
| `rotation.py` | estimare unghi pentru Rotate |

## Exemplu: clasificare crop

```python
from PIL import Image
from core.types import BBox
from perception.extractor import crop
from perception.classifier import CaptchaClassifier

image = Image.open("screenshot.png")
clf = CaptchaClassifier("weights/classifier.pt", "weights/class_map.json")

crop_image = crop(image, BBox(100, 200, 500, 320), margin=0.05)
result = clf.predict(crop_image)

print(result["class_key"], result["confidence"], result["captcha_type"])
```

## Exemplu: detector

```python
from PIL import Image
from perception.detector import YoloDetector

detector = YoloDetector("weights/detector.pt")
for det in detector.detect(Image.open("screenshot.png")):
    print(det.type, det.bbox, det.conf)
```

## Exemplu: OCR

```python
from PIL import Image
from perception.ocr import TrOCRReader

ocr = TrOCRReader("weights/trocr")
print(ocr.read(Image.open("captcha.png")))
```

## Dependențe

```bash
pip install torch torchvision pillow numpy opencv-python
pip install ultralytics transformers
```

`classifier.py` are nevoie doar de `torch`, `torchvision`, `pillow`, `numpy`.
`detector.py` are nevoie de `ultralytics`.
`ocr.py` are nevoie de `transformers`.

## Weights

```text
weights/classifier.pt      # deja antrenat
weights/detector.pt        # după YOLO
weights/trocr/             # după OCR
```

`weights/` e în `.gitignore` — nu se commitează.

## Maparea claselor

Clasificatorul întoarce 18 clase de dataset. `to_captcha_type()` le traduce
în `CaptchaType` din `core/types.py`. Maparea e **provizorie** și se confirmă
cu A și B înainte de integrarea finală.

## Integrare cu orchestratorul

Dacă ai deja un `Detection` cu bbox:

```python
from perception.integration import classify_browser

result = classify_browser(self.browser, det)
if result:
    print(result["class_key"], result["confidence"], result["captcha_type"])
```

Sau, dacă ai deja screenshot-ul:

```python
from perception.integration import classify_detection

result = classify_detection(screenshot, det, margin=0.02)
```

`result["class_key"]` îți spune subtipul (ex. `grid_3x3_selection`), iar
`result["captcha_type"]` îl traduce în `CaptchaType`.

## Checklist pentru prietenul cu orchestratorul

1. `git pull` (pentru `perception/` și `scripts/check_classifier.py`)
2. pune `outputs.tar.gz` în rădăcina repo-ului și rulează:
   ```bash
   tar -xzf outputs.tar.gz
   ```
   → apare `weights/classifier.pt`
3. instalează dependențele:
   ```bash
   pip install -r requirements-perception.txt
   ```
4. verifică:
   ```bash
   python scripts/check_classifier.py
   ```
5. în solver/orchestrator:
   ```python
   from perception.integration import classify_browser
   result = classify_browser(self.browser, det)
   ```
