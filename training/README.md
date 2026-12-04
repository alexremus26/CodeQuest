# training/ — ghid rapid (pentru Omul C)

Aici transformi dataset-ul în `classifier.pt` (creierul care recunoaște tipul
de CAPTCHA) și în graficele pentru prezentare.

## Ce e în folder

```text
training/
├── data/
│   ├── parsers.py        # citește fiecare folder din dataset (formate diferite)
│   ├── split.py          # face manifest.csv + split 80/10/10
│   └── datasets.py       # Dataset PyTorch + augmentări (pentru antrenare)
├── train_classifier.py   # EfficientNet-B0, 2 faze
└── plots.py              # curbe loss/acc + confusion matrix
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

## Reguli de care să nu uiți

- **Fără flip / rotație** la augmentări: strică `inverted-letter` și
  `rotated-letter` (vezi `training/data/datasets.py`).
- **Nu antrenezi pe CPU**: durează zile. Folosește RunPod (permis de regulament).
- `dataset/`, `weights/` și `runs/` nu se pun în git.
- Dacă schimbi numele unei clase, schimbi doar `CLASS_SPECS` din `parsers.py`.
