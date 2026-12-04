# Click Captcha (`solvers/click.py`)

Pagina: https://2captcha.com/demo/clickcaptcha

## Cum arată CAPTCHA-ul
- Widget ~200×230 px (pe screenshot 1280×900: x≈405..605, y≈278..508), o singură imagine JPEG.
- Sus e o bandă albă (~30 px) cu textul „Select in this order:” și, în dreapta, **3 iconițe negre de ~13–17 px**
  (pe pagina actuală: bicicletă, cheie, topor). Ordinea de click e de la stânga la dreapta.
- Dedesubt e o fotografie alb-negru de ~200×195 px, zgomotoasă (flori, bokeh), în care apar aceleași iconițe
  **albe/deschise**, mai mari (~25–35 px, scară ~1.5–2.8×) și rotite. Cheia are contrast mic față de fundal.
- La fiecare click pagina pune un marker roșu numerotat (1, 2, 3). Dedesubt: butoanele **Check** și **Reset**.
- **Imaginea nu variază**: e un fișier static (`captcha-*.jpg`); 6 reîncărcări + o sesiune nouă de browser
  au dat pixeli identici. Solverul nu se bazează pe asta (nimic nu e hardcodat), dar înseamnă că rezultatele de mai
  jos măsoară practic o singură instanță.

## Abordare (CV clasic, `perception/click_icons.py`)
1. **Poza**: cea mai mare componentă gri (saturație mică, nu albă), aproape pătrată, 120–400 px; marginea de sus
   e primul rând „plin” (altfel ar înghiți și banda de text).
2. **Iconițele din instrucțiune**: banda de deasupra pozei, pixeli < 170; proiecția pe coloane → segmente;
   cel mai mare gol orizontal desparte textul de iconițe; segmentele apropiate (≤3 px) se unesc (roțile bicicletei).
3. **Hărți de potrivire**: în poză, harta binară „pixel cu >30 peste media locală 31×31” (iconițele sunt albe),
   ușor încețoșată. Fiecare siluetă din bandă, scalată 1.5–2.8× și rotită 0..345° (pas 15°), e căutată cu
   `cv2.matchTemplate(TM_CCOEFF_NORMED)`; per iconiță păstrăm maximul peste rotații/scări → o hartă de scor.
4. **Candidați + asignare**: vârfurile hărților (4 per iconiță, suprimare ±15 px, max n+3 candidați);
   scorul (iconiță, candidat) = maximul hărții în ±7 px; alegem permutarea unu-la-unu cu suma maximă.
   (Funcția acceptă și `proposals` din altă sursă, de ex. Qwen, dacă va fi nevoie.)
5. Click pe candidați în ordinea iconițelor (0.4 s între ele), apoi `click_label("Check")` (Qwen-VL).

De ce nu Qwen pentru potrivire: Qwen nu recunoaște iconițele de 15 px din bandă („2, ?, 2”, „arrow, triangle”).
Pe poză, Qwen găsește bine iconițele mari dacă îi dai numele („white bicycle/key/axe icon” → box-uri corecte),
dar când i se cere lista lor răspunde „Bicycle, Heart, Key” (lipsește toporul), deci nu poate da singur numele.
CV-ul durează ~0.3 s; tot timpul rămas e apelul Qwen pentru Check (~7 s).

Încercări care n-au mers (pentru context): IoU între forme binare pe candidați de tip „pete luminoase” (top-hat)
a ales pete de bokeh; potrivirea pe contururi (Canny / gradient) a găsit bicicleta dar nu cheia.

## Rezultate
`python -m scripts.try_solver click solvers.click:ClickSolver --n 5` (headless): **5/5 PASS**, timp mediu
**14.3 s** pe încercare (12.7–16.0 s; ~0.3 s CV, ~1.2 s click-uri, restul e Qwen pentru „Check” + așteptări).
Click-uri identice la fiecare încercare: (532,347) bicicletă, (535,487) cheie, (549,410) topor.
Scorurile pe diagonală: 0.73 / 0.84 / 0.80; cel mai apropiat rival per iconiță are 0.59 / 0.68 / 0.69.

Test de robustețe offline (aceeași captură, poza rotită 0/90/180/270°, ground truth rotit corespunzător):
3/4 corecte (la 90° cheia a fost confundată).

## Limitări și riscuri
- Practic o singură instanță testată (imaginea demo e statică) → rata reală pe imagini noi e necunoscută;
  testul cu poza rotită sugerează că merge și pentru alte poziții/rotații, dar nu e garantat.
- Iconițele din bandă sunt foarte mici; iconițe cu forme asemănătoare (ex. cheie vs. topor) se pot confunda,
  mai ales când sunt multe pete luminoase (flori, bokeh) în poză. Cheia are contrast mic.
- Pragurile (170 pentru bandă, +30 peste media locală, scări 1.5–2.8×) sunt alese pe această pagină.
- Dacă widget-ul e redat la alt zoom, intervalul de scări poate trebui lărgit.
- Nu se face Reset/reîncercare dacă verificarea pică.
- Plan B nefăcut (nu a fost nevoie): YOLO sintetic cu o clasă „icon” (iconițe din bandă inversate/rotite pe fundaluri)
  pentru candidați.
- Fallback testat dar neintegrat: Qwen ca propunător de candidați. `locate_region(poza, "white pictogram")`
  repetat, cu box-ul găsit acoperit de culoarea mediană, a dat cele 3 iconițe corecte în 3 apeluri (~7 s fiecare);
  centrele lor pot fi date ca `proposals=` la `solve_positions`, care face apoi doar asignarea (pe candidații
  adevărați asignarea e corectă). Merită activat dacă pe imagini noi vârfurile hărților nimeresc pete de bokeh.

## Schimbări cerute în cod comun
Niciuna.

## Înregistrare
```python
from solvers.click import ClickSolver
register(ClickSolver(grounder))
```
