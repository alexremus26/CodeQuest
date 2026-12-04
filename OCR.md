# OCR pentru CAPTCHA — ce am construit și de ce

Documentul explică, pas cu pas, partea de OCR din proiect: ce problemă rezolvă,
cum funcționează modelul, ce a mers și ce nu, cum a fost antrenat pe RunPod și
cum se folosește rezultatul. Scris pentru cineva care nu a lucrat la partea asta
și vrea să o înțeleagă sau să o predea mai departe.

---

## 1. Problema

Un CAPTCHA „classic character" arată așa: o imagine de 160×60 px cu **6
caractere** alfanumerice, pe fundal alb, cu linii și puncte de zgomot deasupra.
Scopul OCR-ului: primești imaginea (un crop) și întorci textul, de exemplu
`hIJXnF`.

Datasetul oficial are **99.997 de imagini**, fiecare cu eticheta în numele
fișierului (`hIJXnF.png` → `hIJXnF`). Alfabetul are **62 de caractere**:
`0-9`, `A-Z`, `a-z` — deci majusculele și minusculele sunt clase diferite.

---

## 2. Status și evaluare

Nu există în repo un checkpoint, un bundle sau un fișier de predicții pentru
modelul adaptat. Din acest motiv nu publicăm aici cifre de exactitate,
confidence sau viteză: ar fi rezultate fără artefacte verificabile. După ce
antrenezi modelul sau primești bundle-ul separat, rulează comenzile de mai jos
și folosește metricile produse local.

Checkpoint așteptat: `weights/ocr.pt` (git-ignored; configurația din §6
folosește input 40×192). `training/train_ocr.py` scrie local
`weights/ocr_meta.json` și `runs/ocr_test_predictions.csv`; acestea nu sunt
comise.

### Comenzi de evaluare

```bash
# split-ul clasic de test, single-view
python -m scripts.eval_ocr --weights weights/ocr.pt \
    --root "dataset/dataset/classic character CAPTCHA" --split test

# același split, cu TTA 3 view-uri
python -m scripts.eval_ocr --weights weights/ocr.pt \
    --root "dataset/dataset/classic character CAPTCHA" --split test --tta

# rândurile reale din split-ul combinat real + sintetic
python -m scripts.eval_ocr --weights weights/ocr.pt \
    --root "dataset/dataset/classic character CAPTCHA" \
    --extra-root data/synthetic_style --split test --domain real --tta

# toate rândurile din split-ul combinat
python -m scripts.eval_ocr --weights weights/ocr.pt \
    --root "dataset/dataset/classic character CAPTCHA" \
    --extra-root data/synthetic_style --split test --domain all

# un folder sintetic separat (holdout)
python -m scripts.eval_ocr --weights weights/ocr.pt \
    --root data/synthetic_eval --split all --tta

# o singură imagine cu răspuns cunoscut (read_result folosește TTA)
python -m scripts.eval_ocr --weights weights/ocr.pt \
    --image path/to/crop.png --answer hIJXnF
```

`--domain` se aplică după split: `real` = imaginile din `--root`, `synthetic`
= imaginile din `--extra-root`; pentru un folder sintetic standalone folosește
`--domain all` (implicit). `scripts/eval_ocr.py` poate fi rulat și direct
(`python scripts/eval_ocr.py ...`).

---

## 3. Arhitectura

Am ales **CRNN + CTC**, nu TrOCR. Motivul e concret: TrOCR-small are ~62M
parametri și input 384×384; fine-tuning-ul nu încape confortabil pe 8 GB RAM.
CRNN-ul nostru are **8.7M parametri**, antrenează pe M2 și pe GPU și este
arhitectura clasică pentru CAPTCHA.

```
imagine RGB/L (orice dimensiune)
        │
        ▼
prepare_image(): grayscale + autocontrast + resize păstrând aspectul + pad negru
        │  → tensor (1, H, W) din checkpoint (configurația de domeniu: 40×192)
        ▼
CNN (5 blocuri conv + BatchNorm + ReLU + pooling)
        │  → hartă de trăsături (B, 512, 1, 47) la 40×192
        ▼
BiLSTM 2 straturi, 256 ascunse pe direcție
        │  → secvență (T = W/4 - 1 = 47, B, 512) la 192
        ├──────────────► CTC head: Linear(512 → 63) → log_softmax
        │                  63 = 62 caractere + 1 blank
        │                  (folosit la inferență)
        ▼
aux head: segment pooling pe lungimea fixă a etichetelor → Linear(512 → 63) → CE
           (doar la antrenare; dezactivat când lungimile diferă, vezi §5)
```

### De ce CTC?

O problemă ascunsă: eticheta are de obicei 4–7 caractere (6 în datasetul
clasic), dar modelul produce **T = W/4 - 1 poziții** (47 la 192 px; un caracter
sau „blank" la fiecare pas). Nu știm dinainte care poziție corespunde cărei
litere. CTC rezolvă exact asta: calculează loss-ul fără să ne ceară alinierea
manuală, însumând peste toate alinierile posibile.

La citire (inferență) folosim **greedy decode**:
1. la fiecare pas luăm clasa cu probabilitatea maximă;
2. eliminăm repetițiile consecutive;
3. eliminăm `blank`;
4. rezultatul e textul, iar confidence = media probabilităților caracterelor păstrate.

### Preprocesarea

`perception/ocr.py::prepare_image`:
- convertește la grayscale (culoarea nu ajută la recunoașterea literelor);
- `autocontrast` — normalizează contrastul, util pentru crop-uri reale;
- resize păstrând aspectul (nu „strivim" literele), apoi pad negru la
  dimensiunea din checkpoint (configurația de domeniu: 40×192), centrat.

Padding-ul negru e important: modelul a văzut același tip de padding la
antrenare, iar inferența face identic.

---

## 4. Datele și antrenarea

### Split

- 93.997 train / 3.000 validare / 3.000 test (3% / 3%) pe datasetul clasic,
  split determinist cu seed 42, amestecat o singură dată.
- Etichetele vin din numele fișierului; nu e nevoie de manifest.
- Datasetul clasic are exact 6 caractere; datele sintetice de domeniu au 4–7.
  Head-ul auxiliar se folosește doar când toate etichetele au aceeași lungime,
  deci este dezactivat automat la mixul cu lungimi variabile.

### Augmentări (doar pe train)

- rotație mică (±4°), translație, scală, shear;
- brightness/contrast jitter, invert ocazional;
- JPEG recompression și Gaussian blur ocazional.

**Fără flip orizontal** (ar transforma literele în oglinzi) și fără rotații
mari — literele trebuie să rămână drepte.

### Hiperparametri (configurație de exemplu)

```
batch 128 · lr 1e-3 (AdamW, cosine) · 60 epoci max · early stopping patience 8
aux-weight 0.5 · imagini 40×192 · 8 DataLoader workers
```

Viteza depinde de GPU/CPU și de backend; nu publicăm cifre de throughput fără
un benchmark reproductibil în repo.

---

## 5. Problema mare: CTC colapsa

Aici e partea cea mai importantă de înțeles, pentru că altfel codul pare
„stricat".

### Simptom

Modelul prezicea **același text pentru toate imaginile**, iar loss-ul se bloca
pe o soluție trivială. Se întâmpla identic pe M2 și pe GPU, deci nu era un bug
de backend.

### Diagnostic

Am comparat seturi mici și mari, cu și fără pierderea auxiliară. Concluzia
calitativă: arhitectura și datele sunt corecte; CTC are un **optim trivial
foarte stabil** — să ignore inputul și să emită o distribuție constantă
(aproximativ distribuția marginală a caracterelor). Pe seturi mici modelul e
forțat să distingă imaginile; pe mii de imagini semnalul e prea diluat și
rămâne blocat. Metricile exacte se obțin local, cu comenzile din §2.

### Soluția: pierdere auxiliară pe poziții fixe

Am adăugat un head secundar care clasifică **poziții fixe** (de exemplu 6
poziții pe datasetul clasic). Secvența de trăsături (T = W/4 - 1) e împărțită
în atâtea segmente câte caractere are eticheta (se ignoră 12% la margini,
pentru padding), se face media fiecărui segment și se aplică un `Linear` → 63
clase. Se calculează cross-entropy față de caracterele reale. Head-ul se
folosește doar când toate etichetele au aceeași lungime.

Loss-ul total:

```
loss = CTC_loss + 0.5 × CE_pe_L_poziții
```

De ce funcționează: CTC are nevoie să descopere singur alinierea, ceea ce e
greu la început; CE-ul pe poziții știe exact ce caracter trebuie la fiecare
poziție, deci dă gradient dens și imediat. CNN-ul învață rapid să recunoască
literele, iar apoi și CTC-ul converge.

Head-ul auxiliar se folosește **doar la antrenare**. La inferență rămâne CTC
(`aux_length=None`), deci modelul citit e în continuare un CRNN+CTC generic.

După această schimbare, CTC a început să convergă. Nu păstrăm cifre din run-ul
istoric fără artefacte; evaluarea se face cu comenzile din §2.

---

## 6. Domeniu real (2captcha Normal)

Site-ul real schimbă stilul față de dataset: litere **albe cu contur roșu
închis și umbră 3D**, fundal alb cu puncte roșii, text scurt (widget-ul live
folosește 5 caractere; datele de antrenare folosesc 4–7), font greu (Arial
Black-like), imagine JPEG. Modelul inițial (antrenat pe litere pline, lungime
6) greșea sistematic pe acest domeniu.

**Regulă:** imaginea fixă de pe 2captcha este folosită **doar pentru test**,
niciodată în antrenare. Nu copiați imaginea în dataset, nu o includeți în
`--extra-root` și nu generați date sintetice care vizează exact răspunsul ei;
aceea ar fi hardcodare, nu adaptare de domeniu.

Ce am adăugat:

1. **Lungimi variabile 4–7.** `collate_ocr_batch` pad-ează țintele și trimite
   `target_lengths` la CTC; head-ul auxiliar de lungime fixă se dezactivează
   când etichetele au lungimi diferite.
2. **Dataset sintetic în stilul real** (`training/data/synthetic.py`):
   - 5 fonturi grele (Arial Black, Archivo Black, Liberation, DejaVu, FreeSans);
   - fill alb, contur colorat, umbră 3D; puncte/linii colorate; zgomot dens;
   - lungimi 4–7, overlap/spațiere configurabil;
   - opțiuni generice de hard-example mining (`--require-char`,
     `--require-bigram`), strict pentru clase de caractere confundabile; nu se
     folosesc pentru a forța șirul fix de test.
3. **Mixare cu datasetul** prin `--extra-root`: se pot adăuga seturi
   sintetice generice (fără a ținti un șir live fix). Numărul și compoziția
   exactă a seturilor se aleg la antrenare; nu sunt hardcodate aici.
4. **Augmentări**: JPEG recompression (40–90), blur, invert, contrast.
5. **TTA la inferență** (`OCR.read()`): original + median3 + invert, fuziune
   pe fiecare poziție după probabilitatea caracterului. `read_batch()` rămâne
   view-ul unic, rapid.
6. **Height-agnostic**: medie pe înălțime după CNN, ca modelul să accepte și
   intrări mai înalte (64×256).

Evaluarea se face cu `scripts/eval_ocr.py`; pentru split-ul combinat
real + sintetic folosiți `--extra-root`, `--split test` și `--domain real`
(sau `--domain all`), iar pentru TTA adăugați `--tta`. Comenzile complete sunt
în §2. Nu publicăm aici rezultate fără checkpoint/predicții comise.

Comenzi de generare și antrenare (pe GPU):

```bash
python -m training.data.synthetic --out data/synthetic_style --count 80000 \
    --font /usr/share/fonts/truetype/msttcorefonts/Arial_Black.ttf \
    --font /workspace/fonts/ArchivoBlack-Regular.ttf \
    --font /usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf \
    --font /usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf \
    --font /usr/share/fonts/truetype/freefont/FreeSansBold.ttf

# `--init` este opțional: folosește un checkpoint de bază dacă îl ai.
python -m training.train_ocr --root "dataset/dataset/classic character CAPTCHA" \
    --extra-root data/synthetic_style --init weights/ocr.pt \
    --device cuda --img-height 40 --img-width 192 \
    --epochs 2 --lr 5e-5 --aux-weight 0
```

## 7. RunPod (exemplu de workflow GPU)

Pe M2 antrenarea completă este nepractică; workflow-ul de mai jos este pentru
un pod RunPod. Nu există artefacte de antrenare în repo.

Pași folosiți:

1. Plugin-ul oficial RunPod instalat în Claude Code
   (`claude plugin marketplace add runpod/runpod-plugins-official` +
   `claude plugin install runpod@runpod`).
2. Cheie SSH generată local (`ssh-keygen -t ed25519`), cheia publică adăugată
   în `~/.ssh/authorized_keys` pe pod din web terminal.
3. Proiectul urcat cu `rsync` (fără `.venv`, `.git`, dataset).
4. Datasetul arhivat cu `tar` (1.3 GB) și urcat cu `rsync`; extras pe pod.
5. Antrenare în background cu `setsid nohup`, log în `/workspace/train.log`.
6. Eventualele artefacte locale se descarcă cu `rsync` în `weights/` și
   `runs/`; nu se comit.

Comanda de antrenare pe GPU:

```bash
python -m training.train_ocr \
    --root "/workspace/data/classic character CAPTCHA" \
    --device cuda --batch-size 128 --workers 8 \
    --epochs 60 --lr 1e-3 --aux-weight 0.5 --patience 8
```

> Detaliile de conectare (IP, port, cheie) sunt efemere și **nu** se pun în
> repo. Pod-ul trebuie oprit din consola RunPod când nu mai e folosit.

---

## 8. Cum se folosește modelul

```python
from PIL import Image
from perception.ocr import OCR

reader = OCR("weights/ocr.pt")          # alege MPS/CUDA/CPU automat
text = reader.read(Image.open("captcha.png"))
print(text)                             # "hIJXnF"

result = reader.read_result(image)      # OCRResult(text=..., confidence=...)
batch = reader.read_batch([img1, img2]) # listă de OCRResult
```

- `OCR` încarcă checkpoint-ul, reconstruiește CRNN-ul și rulează pe device-ul
  ales. Poți forța `device="cpu"` (pe M2 e chiar puțin mai rapid).
- `read()` folosește **TTA 3 view-uri** (original + median3 + invert), pentru
  robustețe pe stilul real; `read_batch()` rămâne view-ul unic, rapid, iar
  `read_result_single()` întoarce rezultatul fără TTA.
- Pentru batch-uri cu TTA: `read_batch_tta([img1, img2])`.

> Implementarea CRNN stă în `perception/crnn_ocr.py` și e re-exportată lazy din
> `perception/ocr.py`, ca `import perception.ocr` să meargă și pe o mașină fără
> torch (ex. `MockOcr` în agentul de browser). API-ul public rămâne cel de mai
> sus.

### Export (TorchScript / ONNX)

```bash
python -m scripts.export_ocr
```

Produce:

```text
weights/ocr_ts.pt              # TorchScript (graful modelului, fără cod Python)
weights/ocr.onnx               # ONNX, batch dinamic
weights/ocr_export_meta.json   # charset, nume input/output, diferențe vs eager
```

Scriptul compară TorchScript/ONNX cu modelul eager și scrie diferențele în
`weights/ocr_export_meta.json`. Fișierele exportate și meta sunt locale; nu sunt
comise și nu publicăm aici valori fără un export reproductibil.

Semnătura ONNX:
- input `images`: `float32`, shape `(batch, 1, H, W)` cu H×W din checkpoint
  (configurația de domeniu: **40×192**), normalizat la `[-1, 1]`
  (adică exact tensorul din `image_to_tensor(prepare_image(img))`);
- output `log_probs`: `(T, batch, 63)`, `T = W/4 - 1` (47 pentru 192);
- decodare: `greedy_decode(log_probs, idx_to_char)` din `perception.crnn_ocr`
  (sau TTA-ul din `OCR.read`).

Preprocesarea și decodarea rămân în Python — exportul conține doar rețeaua.

### Reantrenare

```bash
# local, test rapid pe un subset
python -m training.train_ocr --limit 2000 --epochs 100 --lr 1e-3

# GPU, run complet
python -m training.train_ocr --device cuda --batch-size 128 --workers 8 \
    --epochs 60 --lr 1e-3 --aux-weight 0.5
```

### Teste

```bash
pytest tests/test_ocr.py tests/test_eval_ocr.py tests/test_plots.py -q
```

---

## 9. Fișiere create

```text
perception/ocr.py               # fațadă: MockOcr / TrOCRReader + re-export lazy
perception/crnn_ocr.py          # modelul CRNN, preprocesare, greedy decode, TTA, clasa OCR
training/train_ocr.py           # antrenare, metrici, early stopping, checkpoint
training/data/ocr_dataset.py    # scanare dataset, split, augmentări, collate lungimi variabile
training/data/synthetic.py      # generator CAPTCHA în stilul real (fonturi, umbră, overlap)
scripts/eval_ocr.py             # evaluare folder/imagine, split/domain/TTA
scripts/export_ocr.py           # export TorchScript + ONNX
training/plots.py               # plot_ocr_curves() + plot_ocr_stages() pentru loguri locale
tests/test_ocr.py               # teste OCR
tests/test_eval_ocr.py          # teste pentru split/domain/TTA
tests/test_plots.py             # teste pentru curbele pe etape
training/README.md              # secțiunea OCR (comenzi)

weights/ocr.pt                  # checkpoint local (git-ignored)
weights/ocr_best.pt             # cel mai bun checkpoint de validare (local)
weights/ocr_chars.json          # alfabetul, cu blank=0 (local)
weights/ocr_meta.json           # metrici locale (git-ignored)
runs/ocr_log.csv                # o linie per epoch (local)
runs/ocr_test_predictions.csv   # truth vs prediction pe test (local)
runs/plots/ocr_curves.png       # loss / exact-match / CER (local)
```

---

## 10. Limitări și pași următori

- **Lungimi 4–7.** Modelul a văzut 4–7 caractere; în afara intervalului nu e
  garantat. Pentru MTCaptcha (lungimi variabile) e nevoie de crop-uri reale
  pentru evaluare/antrenare.
- **Doar `classic character` + stilul 2captcha Normal.** Nu a fost antrenat pe
  `distorted-word` sau alte clase cu text; acelea cer alt tip de OCR.
- **TTA-ul e doar în Python** (`OCR.read()`); exportul ONNX conține view-ul
  unic. Pentru TTA cu ONNX, rulează cele 3 view-uri și fuzionează rezultatele.
- **Interdicție de hardcodare:** imaginea reală de pe 2captcha este folosită
  doar la test, niciodată în antrenare. Nu copiați imaginea în dataset, nu o
  adăugați la `--extra-root` și nu generați date care vizează exact textul ei.
- **Integrarea în solveri** (`solvers/normal.py`, `solvers/mtcaptcha.py`) nu e
  făcută — `perception/ocr.py` e interfața gata de folosit.
- **Curbe:** `runs/plots/ocr_curves.png` se generează local după un run real;
  nu este comisă. `training/plots.py::plot_ocr_stages` poate desena loguri
  locale pe etape, dar nu există în repo o figură sau metrici pentru modelul
  adaptat.
- Modelul poate fi îmbunătățit cu un backbone pretrained, dar pentru 8 GB și
  timpul disponibil, CRNN-ul antrenat de la zero e alegerea corectă.

---

## 11. Glosar

- **CRNN** — Convolutional Recurrent Neural Network: CNN pentru imagini + RNN
  pentru secvență.
- **CTC** — Connectionist Temporal Classification; loss care aliniază automat
  secvența prezisă cu eticheta, fără aliniere manuală.
- **blank** — clasă specială CTC pentru „nimic aici"; se elimină la decodare.
- **greedy decode** — decodare simplă: argmax pe fiecare pas, colapsă repetiții,
  scoate blank.
- **exact-match** — procentul de CAPTCHA-uri citite perfect (toate
  caracterele).
- **CER** — Character Error Rate: distanța Levenshtein împărțită la numărul de
  caractere reale.
- **MPS** — backend-ul PyTorch pentru GPU-ul Apple Silicon.
- **aux loss** — pierderea auxiliară pe poziții fixe, folosită doar la
  antrenare ca să spargă colapsul CTC; se activează doar când toate etichetele
  au aceeași lungime.
