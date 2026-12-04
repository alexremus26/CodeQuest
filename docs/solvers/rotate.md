# Rotate Captcha (`https://2captcha.com/demo/rotatecaptcha`)

## Cum arată CAPTCHA-ul
- O imagine într-un cerc (~118×118, contur la r≈55px, centru ≈ (504, 336) la 1280×900), cu câte o săgeată curbă de fiecare parte (butoane 48×48, fără text), apoi `Check` și `Reset` dedesubt.
- **Un click = 15°.** Săgeata din **stânga** (aria-label „Rotate right”) rotește în sens **orar** (+15°), cea din dreapta anti-orar. Măsurat din screenshot-uri înainte/după (și confirmat în DOM doar la investigare: `rotate(15deg)`, `30deg`, ...).
- **Imaginea e mereu aceeași** (un asset static, un cerb gri 3D decupat pe fundal alb): două reîncărcări dau screenshot-uri identice pixel cu pixel. Pornește aproape cu capul în jos.
- **„Drept” = exact o poziție din 24.** Brute-force (script de test, cu DOM ca ground truth): trece **doar** rotirea de 165° orar (11 click-uri pe săgeata stângă); 150° și 180° pică. Nu există toleranță: estimatorul trebuie să fie corect la 15°.

## Abordare
1. **Localizare din pixeli** (`perception/rotate_angle.py::find_widget`): `cv2.HoughCircles` găsește cel mai mare cerc (r 40–120), raza se rafinează pe profilul radial (inelul cel mai închis). Săgețile = cea mai mare componentă întunecată în banda orizontală a cercului, la stânga și la dreapta. Fără Qwen la pasul ăsta (săgețile nu au text; Hough e instantaneu și determinist).
2. **Pas și sens măsurate, nu presupuse**: un click de probă pe săgeata stângă; comparăm discul înainte/după cu toate rotirile −90…+90° (MSE) → `delta` (aici +15°).
3. **Unghiul „drept” cu CLIP ViT-L/14 zero-shot** (`openai/clip-vit-large-patch14`, open-weights, deja în cache-ul HF local). Pentru fiecare din cele 24 de rotiri ale discului (cu margine albă de 30px), scor = media similarității cu prompturi „upright” minus media cu „upside-down / rotated / tilted / sideways”. Mediem cu imaginea oglindită rotită invers (oglinda unei imagini drepte e tot dreaptă), ca să anulăm preferința CLIP pentru o anumită orientare a subiectului. Argmax → unghiul țintă.
4. Click de `n` ori pe săgeata care ajunge acolo din mai puține click-uri, apoi `Check` găsit de Qwen (`click_label`).

Scoruri CLIP pe cerb (după margine albă): 165° → 1.65, 150° → 1.21, 180° → 0.70; toate celelalte < 0.7.

### De ce nu celelalte variante
- **Qwen-VL zero-shot**: 3B nu are cum să distingă fiabil 150/165/180; în plus fiecare apel ia ~7s (24 de candidați ≈ 3 min) și concurează pentru GPU-ul partajat. CLIP dă un scor continuu per candidat într-un singur batch.
- **Regresor auto-supervizat (B)**: pozele drepte locale sunt peisaje (`rotation‐block/*_bg.png`) și scene de stradă (`3×3 grid selection`): un model antrenat pe ele învață „cerul e sus”, care nu se aplică pe un obiect decupat pe alb. CLIP a văzut deja milioane de obiecte drepte. Perechile `_tg/_bg` din dataset au un CSV cu traiectorii de mouse, nu unghiuri.

## Rezultate
`.venv/bin/python -m scripts.try_solver rotate solvers.rotate:RotateSolver --n 5` (headless):

| Încercări | PASS | Timp mediu | Răspuns |
|---|---|---|---|
| 5 | **5/5** | 38 s | după click-ul de probă: încă 150° orar = 10 click-uri (total 11 × 15° = 165°, singura poziție acceptată) |

Timpul e dominat de CLIP pe MPS (48 de imagini, GPU partajat cu Qwen) și de Qwen pentru `Check` (~7 s); click-urile ~0.4 s fiecare.

Generalizare (offline, `runs/scratch_rotate/eval_ds.py`, CPU): poze drepte din dataset decupate circular, rotite aleator cu multiplu de 15°, aceeași funcție `best_angle`:

| Set (n=20 fiecare) | Exact (24 de clase) | ±15° |
|---|---|---|
| `rotation‐block/*_bg.png` (peisaje) | 60% | 70% |
| `3×3 grid selection` (o plăcuță de stradă, cu zgomot) | 45% | 60% |

Deci CLIP zero-shot e mult peste întâmplare (4%), dar nu e infailibil pe imagini arbitrare. Pe pagina demo trece pentru că imaginea (cerbul) e fixă și scorul ei are o margine clară. Dacă organizatorii schimbă imaginea, primul pas ar fi un cap liniar antrenat pe embedding-urile CLIP ale pozelor din dataset rotite (auto-supervizat, câteva minute pe CPU).

## Limitări și riscuri
- Toleranța e zero: o eroare de 15° = FAIL. Marginea CLIP pe cerb e 0.44 (1.65 vs 1.21), deci o altă imagine (dacă site-ul ar schimba asset-ul) ar putea pica la o poziție vecină.
- CLIP ViT-L rulează pe MPS (~1.7GB RAM în plus față de Qwen); primul apel încarcă modelul (~5s).
- Hough presupune un cerc cu contur închis la culoare pe fundal deschis și săgeți întunecate de o parte și de alta (așa e pagina demo).
- Click-ul de probă presupune că săgeata stângă rotește; dacă nu se schimbă nimic, solverul raportează eroare.

## Schimbări cerute în cod comun
Niciuna. Dependențe noi: niciuna (torch, transformers, opencv deja instalate; CLIP deja în `~/.cache/huggingface`).

## Linia de înregistrare
```python
from solvers.rotate import RotateSolver
register(RotateSolver(grounder))
```
