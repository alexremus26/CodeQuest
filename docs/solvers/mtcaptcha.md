# MTCaptcha (`solvers/mtcaptcha.py`)

## Cum arată CAPTCHA-ul
- Pagina `https://2captcha.com/demo/mtcaptcha`: widget-ul e un iframe (`service.mtcaptcha.com`, ~300×178 la x≈355, y≈278).
  Conține o imagine cu text distorsionat (~286×74 px, la x≈362–648, y≈307–381), o iconiță audio
  în colțul stânga-sus al imaginii, câmpul „Enter text from image”, un buton refresh în dreapta câmpului și
  „Powered by MTCaptcha™”. Sub iframe sunt butoanele paginii **Check** și **Reset**.
- Textul are **4–6 caractere**, litere mari/mici și cifre, peste o fotografie de fundal, de obicei cu o elipsă
  colorată care inversează culorile literelor de sub ea. Imaginea se schimbă la fiecare încărcare.
- **Validarea se face în iframe, automat**, imediat ce textul scris are lungimea corectă (nu trebuie Enter):
  - corect → bifă verde în locul iconiței refresh + „Verified Successfully” sub câmp;
  - greșit → imagine nouă și câmp golit;
  - prea scurt → mesaj roșu „Characters missing, please complete...” și textul rămâne în câmp.
- Apoi butonul **Check** al paginii afișează „Captcha is passed successfully!” (sau „Incorrect captcha answer”
  dacă widget-ul nu e verificat).
- **Nu contează majusculele**: pentru imaginea „jMIE” am scris „JMIE” și a trecut (bifă verde + PASS la Check).
  Pentru „2rxob/2rx0b” am scris „2rxob” și a trecut.

## Abordare
1. Qwen `locate_region("distorted CAPTCHA text image")` și `locate_region("text input field")` pe screenshot
   (o singură dată; widget-ul nu se mișcă între încercări).
2. OCR pe crop-ul imaginii cu **Qwen-VL + margine albă de 40px** (ca la Normal), alternând două prompturi
   (simplu / „4–6 caractere, ignoră fundalul și elipsa”). Literele chirilice asemănătoare („ксър”) sunt mapate
   la latină, apoi păstrăm doar caractere alfanumerice ASCII. CRNN-ul echipei rămâne doar ca rezervă dacă
   grounder-ul nu are `ask` (vezi măsurătoarea de mai jos).
3. Dacă citirea are ≥4 caractere: click pe câmp, `type(text)`, așteptare 2.5s.
4. Verificare vizuală în screenshot (fără DOM): pixeli verzi pe rândul câmpului, până la marginea dreaptă a
   imaginii (bifa ia locul iconiței refresh) → click pe „Check” (`click_label`) și gata.
5. Fără bifă:
   - imaginea s-a schimbat → răspuns greșit, MTCaptcha a dat deja una nouă → citim din nou;
   - imaginea e aceeași (text prea scurt) sau citirea are <4 caractere → Backspace + click pe iconița refresh.
     Recitirea aceleiași imagini nu ajută (Qwen la temperatură 0 dă același text). Iconița (~15px) nu o vede
     Qwen, așa că o poziționăm din box-urile găsite: `x = imagine.x2 − 19`, `y = centrul câmpului`.
   Maxim 5 încercări în același widget; fără bifă nu apăsăm Check (ar da „Incorrect”).

### OCR: Qwen vs CRNN (12 imagini reale, `runs/scratch_mtcaptcha/crops/`, verificate vizual, fără etichete din DOM)
| motor | rezultat |
|---|---|
| CRNN echipă (`weights/ocr.pt`) | 0/12 — ieșire fără legătură („zzz42zs”, „kzset9”) |
| Qwen, prompt simplu + margine | ~6/12 plauzibil corecte (ignorând majusculele); greșeli tipice: I/l, litere sub elipsă, chirilice |
| Qwen fără margine | mai slab (ex. „1110KH” pentru „MnOKM”) |

Pe pagina live, ~30% din imagini sunt citite corect din prima (4 PASS din 14 citiri în rularea finală);
reîncercarea pe imagini noi duce rata pe sesiune la ~80%.

## Rezultate
`scripts/try_solver.py mtcaptcha solvers.mtcaptcha:MTCaptchaSolver --n 5` (versiunea finală):

| # | PASS | răspuns | timp |
|---|---|---|---|
| 0 | da | vcow (încercarea 1) | 40s |
| 1 | da | szbkq (încercarea 5) | 92s |
| 2 | da | VVKFCF (încercarea 2) | 51s |
| 3 | da | SYMsk (încercarea 1) | 42s |
| 4 | nu | 5 citiri greșite | 82s |

**4/5 PASS**, timp mediu ~61s (include încărcarea; ~12s per citire Qwen + scriere + așteptare).
Istoric: prima versiune (alternare cu CRNN, fără refresh) 0/5; cu refresh dar banda pentru bifă prea îngustă 3/5
(o bifă verde a fost ratată); după reparare 4/5.

## Limitări și riscuri
- Rata depinde de OCR: ~30% per imagine. 5 încercări ≈ 80%; `MAX_TRIES` mai mare crește rata (~12s per încercare).
- Ambiguități nerezolvabile fără model mai bun: I/l/1, 0/O (o confuzie 0/o a trecut într-un test manual,
  deci probabil validatorul le tolerează, dar nu e garantat), litere acoperite de elipsă.
- Poziția iconiței refresh e dedusă geometric (19px față de marginea imaginii); dacă MTCaptcha își schimbă
  layout-ul, refresh-ul poate rata → buclă pe aceeași imagine.
- Detecția bifei = prag pe pixeli verzi (g>150, r<100, b<100, >15 pixeli) pe rândul câmpului.
- Multe greșeli la rând ar putea declanșa limitări MTCaptcha (nu am observat în ~40 de încercări).
- CRNN-ul echipei e inutil pe acest stil; ar trebui reantrenat (imaginile din `runs/scratch_mtcaptcha/crops/`
  pot servi ca set de evaluare după etichetare manuală).

## Schimbări cerute în cod comun
Niciuna.

## Linia de înregistrare
```python
register(MTCaptchaSolver(grounder))
```
