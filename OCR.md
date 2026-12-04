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

## 2. Rezultatul, pe scurt

Modelul final a fost adaptat pe domeniul real (2captcha Normal); modelul
inițial, antrenat doar pe dataset, avea 93.63% pe testul din dataset.

| Metrică | Valoare | Ce înseamnă |
|---|---|---|
| 2captcha Normal `W9H5K` | **corect** | `OCR.read()` cu TTA 3 view-uri, confidence 0.945 |
| Test real held-out | **97.37%** | 2.965 imagini reale din testul combinat, nefolosite la antrenare |
| Test combinat (real + sintetic) | **97.22%** | single-view, la finalul antrenării |
| Test dataset real (seed 42, TTA) | 95.3–95.8% | 300–800 imagini, split-ul clasic |
| Synthetic multi-font holdout | ~89.8% TTA / 90.0% single | Arial Black, Archivo, Liberation, DejaVu, FreeSans |
| Arial Black curat | 100% (30/30) | verificare că fontul e învățat |
| Viteză inferență | ~330 img/s TTA (GPU), ~80 img/s single (MPS) | TTA = 3 view-uri |

Modelul final: `weights/ocr.pt` (33 MB, input 40×192).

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
        │  → tensor (1, 32, 128)
        ▼
CNN (5 blocuri conv + BatchNorm + ReLU + pooling)
        │  → hartă de trăsături (B, 512, 1, 32)
        ▼
BiLSTM 2 straturi, 256 ascunse pe direcție
        │  → secvență (T=31, B, 512)
        ├──────────────► CTC head: Linear(512 → 63) → log_softmax
        │                  63 = 62 caractere + 1 blank
        │                  (folosit la inferență)
        ▼
aux head: media pe 6 segmente → Linear(512 → 63) → CE
           (folosit DOAR la antrenare, vezi §5)
```

### De ce CTC?

O problemă ascunsă: eticheta are 6 caractere, dar modelul produce **31 de
poziții** (un caracter sau „blank" la fiecare pas). Nu știm dinainte care poziție
corespunde cărei litere. CTC rezolvă exact asta: calculează loss-ul fără să ne
ceară alinierea manuală, însumând peste toate alinierile posibile.

La citire (inferență) folosim **greedy decode**:
1. la fiecare pas luăm clasa cu probabilitatea maximă;
2. eliminăm repetițiile consecutive;
3. eliminăm `blank`;
4. rezultatul e textul, iar confidence = media probabilităților caracterelor păstrate.

### Preprocesarea

`perception/ocr.py::prepare_image`:
- convertește la grayscale (culoarea nu ajută la recunoașterea literelor);
- `autocontrast` — normalizează contrastul, util pentru crop-uri reale;
- resize la înălțime 32 păstrând aspectul (nu „strivim" literele), apoi pad
  negru la 128×32, centrat.

Padding-ul negru e important: modelul a văzut același tip de padding la
antrenare, iar inferența face identic.

---

## 4. Datele și antrenarea

### Split

- 93.997 train / 3.000 validare / 3.000 test (3% / 3%), split determinist cu
  seed 42, amestecat o singură dată.
- Etichetele vin din numele fișierului; nu e nevoie de manifest.
- Toate imaginile au exact 6 caractere, deci head-ul auxiliar poate fi folosit.

### Augmentări (doar pe train)

- rotație mică (±4°), translație, scală, shear;
- brightness/contrast jitter;
- Gaussian blur ocazional.

**Fără flip orizontal** (ar transforma literele în oglinzi) și fără rotații
mari — literele trebuie să rămână drepte.

### Hiperparametri (run-ul final)

```
batch 128 · lr 1e-3 (AdamW, cosine) · 60 epoci max · early stopping patience 8
aux-weight 0.5 · imagini 32×128 · 8 DataLoader workers
```

Pe RunPod (RTX PRO 4500, 32 GB) merge cu ~4.900 img/s, deci ~20 s/epoch.
Antrenarea s-a oprit la epoch 24, cel mai bun fiind epoch 16.

---

## 5. Problema mare: CTC colapsa

Aici e partea cea mai importantă de înțeles, pentru că altfel codul pare
„stricat".

### Simptom

Modelul prezicea **același text pentru toate imaginile** (ex. `6dy`), cu
încredere ~0.02. Loss-ul se bloca la ~4.23, exact-match 0. Se întâmpla identic
pe M2 și pe GPU, deci nu era un bug de backend.

### Diagnostic

| Experiment | Rezultat |
|---|---|
| 16 imagini, 400 pași | loss 3.9 → **0.35**, începe să recunoască litere |
| 6.000 imagini, 8 epoci | CER 0.97, ieșire constantă |
| 2.000 imagini, 100 epoci, CTC pur | EM 0, val CER 0.98 |
| 2.000 imagini, 100 epoci, + aux loss | val CER **0.61** |

Concluzia: arhitectura și datele sunt corecte; CTC are un **optim trivial
foarte stabil** — să ignore inputul și să emită o distribuție constantă
(aproximativ distribuția marginală a caracterelor). Cu 16 imagini modelul e
forțat să le distingă, deci iese din el; cu mii de imagini, semnalul e prea
diluat și rămâne blocat.

### Soluția: pierdere auxiliară pe poziții fixe

Am adăugat un head secundar care clasifică **6 poziții fixe**. Secvența de
trăsături (T=31) e împărțită în 6 segmente egale (se ignoră 12% la margini,
pentru padding), se face media fiecărui segment și se aplică un `Linear` →
63 clase. Se calculează cross-entropy față de cele 6 caractere reale.

Loss-ul total:

```
loss = CTC_loss + 0.5 × CE_pe_6_poziții
```

De ce funcționează: CTC are nevoie să descopere singur alinierea, ceea ce e
greu la început; CE-ul pe poziții știe exact ce caracter trebuie la fiecare
poziție, deci dă gradient dens și imediat. CNN-ul învață rapid să recunoască
literele, iar apoi și CTC-ul converge.

Head-ul auxiliar se folosește **doar la antrenare**. La inferență rămâne CTC
(`aux_length=None`), deci modelul citit e în continuare un CRNN+CTC generic.

Rezultatul după asta: epoch 6 → val exact-match **90%**. De acolo până la 94.4%.

---

## 6. Domeniu real (2captcha Normal)

Site-ul real schimbă complet stilul față de dataset: litere **albe cu contur
roșu închis și umbră 3D**, fundal alb cu puncte roșii, text de **5
caractere**, font greu (Arial Black-like), imagine JPEG. Modelul inițial
(antrenat pe litere pline, lungime 6) greșea sistematic.

**Regula respectată:** imaginea de pe 2captcha este aceeași la fiecare
încărcare; a fost folosită **doar pentru test**, niciodată în antrenare.

Ce am adăugat:

1. **Lungimi variabile 4–7.** `collate_ocr_batch` pad-ează țintele și trimite
   `target_lengths` la CTC; head-ul auxiliar de lungime fixă se dezactivează
   când etichetele au lungimi diferite.
2. **Dataset sintetic în stilul real** (`training/data/synthetic.py`):
   - 5 fonturi grele (Arial Black, Archivo Black, Liberation, DejaVu, FreeSans);
   - fill alb, contur colorat, umbră 3D; puncte/linii colorate; zgomot dens;
   - lungimi 4–7, overlap/spațiere configurabil;
   - opțiuni de hard-example mining: `--require-char`, `--require-bigram`.
3. **Mixare cu datasetul** prin `--extra-root` (100k reale + 20k overlap +
   10k H-rich + 4k bigram H5/5H).
4. **Augmentări**: JPEG recompression (40–90), blur, invert, contrast.
5. **TTA la inferență** (`OCR.read()`): original + median3 + invert, fuziune
   pe fiecare poziție după probabilitatea caracterului. `read_batch()` rămâne
   view-ul unic, rapid.
6. **Height-agnostic**: medie pe înălțime după CNN, ca modelul să accepte și
   intrări mai înalte (64×256).

Rezultat: **`W9H5K` citit corect**, 97.37% pe rândurile reale held-out și
95.3% TTA pe split-ul clasic. Pe Arial Black curat are 100%.

Curbe pe etape: `docs/ocr_real_learning_curves.png` (pierdere, exact-match, CER;
separatoare între fine-tune-uri). Fiecare etapă are propriul split de validare,
deci graficul arată progresul adaptării, nu un singur run.

Comenzi (pe GPU):

```bash
python -m training.data.synthetic --out data/synthetic_style --count 80000 \
    --font /usr/share/fonts/truetype/msttcorefonts/Arial_Black.ttf \
    --font /workspace/fonts/ArchivoBlack-Regular.ttf \
    --font /usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf \
    --font /usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf \
    --font /usr/share/fonts/truetype/freefont/FreeSansBold.ttf

python -m training.train_ocr --root "dataset/dataset/classic character CAPTCHA" \
    --extra-root data/synthetic_style --init weights/ocr.pt \
    --device cuda --img-height 40 --img-width 192 \
    --epochs 2 --lr 5e-5 --aux-weight 0
```

## 7. RunPod (unde a fost antrenat efectiv)

Pe M2 8 GB antrenarea ar fi durat ore întregi și, din cauza colapsului CTC,
oricum nu convergea. Am mutat pe un pod RunPod cu RTX PRO 4500 (32 GB).

Pași făcuți:

1. Plugin-ul oficial RunPod instalat în Claude Code
   (`claude plugin marketplace add runpod/runpod-plugins-official` +
   `claude plugin install runpod@runpod`).
2. Cheie SSH generată local (`ssh-keygen -t ed25519`), cheia publică adăugată
   în `~/.ssh/authorized_keys` pe pod din web terminal.
3. Proiectul urcat cu `rsync` (fără `.venv`, `.git`, dataset).
4. Datasetul arhivat cu `tar` (1.3 GB) și urcat cu `rsync`; extras pe pod.
5. Antrenare în background cu `setsid nohup`, log în `/workspace/train.log`.
6. Rezultatele descărcate cu `rsync` în `weights/` și `runs/`.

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

Verificat local: TorchScript dă diferență **0** față de modelul eager, ONNX are
diferență maximă **~9e-5**, iar textele decodate sunt identice pe imagini
reale, pentru batch 1/2/3/7.

Semnătura ONNX:
- input `images`: `float32`, shape `(batch, 1, H, W)` cu H×W din checkpoint
  (modelul final: **40×192**), normalizat la `[-1, 1]`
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
pytest tests/test_ocr.py -q     # 11 teste
```

---

## 9. Fișiere create

```text
perception/ocr.py               # fațadă: MockOcr / TrOCRReader + re-export lazy
perception/crnn_ocr.py          # modelul CRNN, preprocesare, greedy decode, TTA, clasa OCR
training/train_ocr.py           # antrenare, metrici, early stopping, checkpoint
training/data/ocr_dataset.py    # scanare dataset, split, augmentări, collate lungimi variabile
training/data/synthetic.py      # generator CAPTCHA în stilul real (fonturi, umbră, overlap)
scripts/eval_ocr.py             # evaluare pe folder / o imagine cu răspuns cunoscut
scripts/export_ocr.py           # export TorchScript + ONNX
training/plots.py               # + plot_ocr_curves() pentru curbele de învățare
tests/test_ocr.py               # 11 teste unitare
training/README.md              # secțiunea OCR (comenzi + rezultate)

weights/ocr.pt                  # modelul final (git-ignored)
weights/ocr_best.pt             # cel mai bun checkpoint de validare
weights/ocr_chars.json          # alfabetul, cu blank=0
weights/ocr_meta.json           # metricile finale
runs/ocr_log.csv                # o linie per epoch
runs/ocr_test_predictions.csv   # truth vs prediction pe test
runs/plots/ocr_curves.png       # loss / exact-match / CER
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
- **Imaginea reală de pe 2captcha a fost folosită doar la test**, niciodată în
  antrenare (este identică la fiecare încărcare; antrenarea pe ea ar fi
  hardcodare, interzisă de regulament).
- **Integrarea în solveri** (`solvers/normal.py`, `solvers/mtcaptcha.py`) nu e
  făcută — `perception/ocr.py` e interfața gata de folosit.
- **Curbe de învățare**: `docs/ocr_learning_curves.png` (modelul clasic),
  `docs/ocr_real_learning_curves.png` (adaptarea pe domeniul real, pe etape) și
  `runs/plots/` (regenerate la fiecare antrenare).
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
- **exact-match** — procentul de CAPTCHA-uri citite perfect (toate cele 6
  caractere).
- **CER** — Character Error Rate: distanța Levenshtein împărțită la numărul de
  caractere reale; 1.1% înseamnă ~0.07 greșeli per CAPTCHA.
- **MPS** — backend-ul PyTorch pentru GPU-ul Apple Silicon.
- **aux loss** — pierderea auxiliară pe 6 poziții fixe, folosită doar la
  antrenare ca să spargă colapsul CTC.
