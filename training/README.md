# training/ — ghid rapid (pentru Omul C)

Aici transformi dataset-ul în `classifier.pt` (creierul care recunoaște tipul
de CAPTCHA) și în graficele pentru prezentare.

## Ce e în folder

```text
training/
├── data/
│   ├── parsers.py        # citește fiecare folder din dataset (formate diferite)
│   ├── split.py          # face manifest.csv + split 80/10/10
│   ├── datasets.py       # Dataset PyTorch + augmentări (pentru clasificator)
│   └── ocr_dataset.py    # Dataset PyTorch pentru OCR (eticheta = numele fișierului)
├── train_classifier.py   # EfficientNet-B0, 2 faze
├── train_ocr.py          # CRNN + CTC pe classic character CAPTCHA
└── plots.py              # curbe loss/acc + confusion matrix + curbe OCR
```

## Pași

### 0. Instalează dependențele (pe RunPod / mașina cu GPU)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-train.txt
```

Pe laptopul fără GPU poți rula doar pașii 1 și 2 (parserul folosește doar
biblioteca standard Python).

### 1. Verifică parserul

```bash
python -m training.data.parsers --root dataset/dataset --show 1
```

Trebuie să vezi 20 de clase și ~190k eșantioane. Dacă o clasă lipsește, numele
folderului nu se potrivește.

### 2. Fă manifestul + split-ul

```bash
python -m training.data.split \
    --root dataset/dataset \
    --out training/data/manifest.csv \
    --cap 3000
```

- `--cap 3000` = maximum 3000 imagini per clasă. **Nu scoate opțiunea**:
  `classic_character` are ~100k și ar trage modelul într-o parte.
- Rezultatul: `training/data/manifest.csv`, cu coloanele
  `image, class_key, label_json, instruction, source, meta_json, split`.
- Split-ul e stratificat: fiecare clasă e împărțită separat 80/10/10.

### Split fără leakage (recomandat pentru cifre honeste)

Dataset-ul are imagini identice în foldere diferite (mai ales la
`rotation_block`, `full_image_grid_selection`, `jigsaw_swap_selection`).
Un split random le poate pune și în train și în test.

Rulează cu `--dedupe`:

```bash
python -m training.data.split \
    --root dataset/dataset \
    --out training/data/manifest_dedup.csv \
    --cap 3000 \
    --dedupe
```

`--dedupe` grupează imaginile byte-identice și trimite tot grupul într-un
singur split. Split-ul rămâne 80/10/10 la nivel de imagine, dar nu mai există
aceeași imagine în train și test.

Verifică rezultatul:

```bash
python - <<'PY'
import csv
from collections import defaultdict
from training.data.split import _file_hash

rows = list(csv.DictReader(open("training/data/manifest_dedup.csv")))
by_hash = defaultdict(set)
for row in rows:
    if row["image"]:
        by_hash[_file_hash(row["image"])].add(row["split"])

print("hash-uri în mai multe split-uri:", sum(1 for s in by_hash.values() if len(s) > 1))
PY
```

Trebuie să afișeze `0`.

### 3. Antrenează clasificatorul

```bash
python -m training.train_classifier \
    --manifest training/data/manifest.csv \
    --epochs1 3 --epochs2 8
```

Produce:

```text
weights/classifier.pt          # modelul
weights/class_map.json         # numele claselor, în ordinea output-ului
weights/model_meta.json        # accuracy + macro-F1
runs/classifier_log.csv        # o linie per epocă
runs/confusion_matrix.npy
runs/test_metrics.json
runs/classification_report.txt
```

### 4. Fă graficele

```bash
python -m training.plots \
    --log runs/classifier_log.csv \
    --cm runs/confusion_matrix.npy \
    --classes weights/class_map.json \
    --metrics runs/test_metrics.json \
    --out runs/plots
```

Rezultă `runs/plots/learning_curves.png` și `runs/plots/confusion_matrix.png`.

## OCR (CRNN + CTC) pe `classic character`

TrOCR-small nu încape confortabil pe 8 GB RAM la fine-tuning, așa că OCR-ul
folosește un **CRNN mic (~8.7M parametri) + CTC**. Merge pe MPS (M2) sau CPU;
dacă backend-ul MPS nu are `CTCLoss`, loss-ul se calculează automat pe CPU.

### 1. Antrenează

```bash
python -m training.train_ocr \
    --root "dataset/dataset/classic character CAPTCHA" \
    --epochs 25 --batch-size 64 --lr 1e-3
```

Eticheta fiecărei imagini e numele fișierului (`hIJXnF.png` → `hIJXnF`), deci
nu ai nevoie de manifest. Opțiuni utile:

- `--limit 6000` — probe rapide, înainte de run-ul complet
- `--device auto|cpu|mps` — `auto` alege MPS când e disponibil
- `--val-fraction` / `--test-fraction` (implicit 3% fiecare)
- `--patience 6` — early stopping pe exact-match-ul de validare

Antrenarea completă este practică pe GPU; pe CPU/MPS este lentă. Nu publicăm
cifre de throughput fără un benchmark reproductibil în repo.

> **De ce `--aux-weight`:** CTC pur cade ușor într-o soluție constantă pe seturi
> mari. Pierderea auxiliară de clasificare pe poziții fixe (implicit `0.5`) dă
> supervizare densă și sparge acel optim;
> modelul rămâne CRNN+CTC, iar inferența folosește CTC. Cu `--aux-weight 0`
> revii la CTC pur. Se activează doar dacă toate etichetele au aceeași lungime.

Pe un GPU (RunPod) antrenarea completă este practică; pe CPU/MPS nu este
recomandată.

Produce:

```text
weights/ocr.pt                  # model + charset + dimensiunea de intrare
weights/ocr_chars.json          # {"blank": 0, "chars": "..."}
weights/ocr_meta.json           # exact-match / CER pe test
runs/ocr_log.csv                # o linie per epocă
runs/ocr_test_predictions.csv   # truth vs prediction, cu confidence
runs/plots/ocr_curves.png       # loss + exact-match + CER
```

### 2. Folosește modelul (agentul)

```python
from PIL import Image
from perception.ocr import OCR

reader = OCR("weights/ocr.pt")          # alege MPS automat
reader.read(Image.open("captcha.png"))  # -> "hIJXnF"
reader.read_result(img)                 # -> OCRResult(text=..., confidence=...)
```

Intrarea poate fi orice crop RGB/L: `prepare_image` face grayscale,
autocontrast și resize cu păstrarea aspectului (pad negru la dimensiunea din
checkpoint; configurația de domeniu folosește **40×192**).

`OCR.read()` folosește **TTA 3 view-uri** (original + median3 + invert) și
fuzionează pe fiecare poziție după probabilitate; `read_batch()` rămâne
view-ul unic, rapid.

### Evaluare

Nu publicăm cifre de exactitate/CER/viteză fără checkpoint și predicții
comise. După un run real, rulează comenzile din `OCR.md` §2, de exemplu:

```bash
python -m scripts.eval_ocr --weights weights/ocr.pt \
    --root "dataset/dataset/classic character CAPTCHA" --split test --tta
```

Pentru split-ul combinat real + sintetic folosește `--extra-root` și
`--domain real|all`; pentru un holdout sintetic separat, `--split all --tta`.
Rezultatele se scriu local în `weights/ocr_meta.json` și
`runs/ocr_test_predictions.csv`.

### Domeniu real (2captcha Normal)

Site-ul real folosește litere **albe cu contur roșu și umbră 3D**, fundal cu
puncte, text scurt (de obicei 5 caractere) și un font greu (Arial Black-like).
Pentru asta:

1. **Lungimi variabile 4–7**: `collate_ocr_batch` pad-ează etichetele și trimite
   `target_lengths` la CTC; head-ul auxiliar se dezactivează când lungimile
   diferă.
2. **Date sintetice** (`training/data/synthetic.py`), generate apoi mixate cu
   datasetul prin `--extra-root`:

```bash
python -m training.data.synthetic --out /workspace/data/synthetic_style \
    --count 80000 --seed 1234 \
    --font /usr/share/fonts/truetype/msttcorefonts/Arial_Black.ttf \
    --font /workspace/fonts/ArchivoBlack-Regular.ttf \
    --font /usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf \
    --font /usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf \
    --font /usr/share/fonts/truetype/freefont/FreeSansBold.ttf

python -m training.train_ocr \
    --root "dataset/dataset/classic character CAPTCHA" \
    --extra-root /workspace/data/synthetic_style \
    --init weights/ocr.pt --device cuda \
    --img-height 40 --img-width 192 \
    --epochs 2 --lr 5e-5 --aux-weight 0
```

Opțiuni utile de generator: `--spacing-min/-max` (overlap), `--shadow-prob`,
`--uppercase-prob`, `--dots-min/-max`. `--require-char` / `--require-bigram`
sunt pentru hard-example mining **generic** (clase de caractere confundabile),
nu pentru a forța un șir live fix.

**Interdicție de hardcodare:** imaginea reală de pe 2captcha a fost folosită
doar la test, niciodată la antrenare. Nu o copia în dataset/`--extra-root` și
nu genera date care vizează exact textul ei.

## Reguli de care să nu uiți

- **Fără flip / rotație** la augmentări: strică `inverted-letter` și
  `rotated-letter` (vezi `training/data/datasets.py`).
- **Nu antrenezi pe CPU**: run-ul complet este mult prea lent. Folosește un GPU
  (RunPod este permis de regulament).
- `dataset/`, `weights/` și `runs/` nu se pun în git.
- Dacă schimbi numele unei clase, schimbi doar `CLASS_SPECS` din `parsers.py`.
