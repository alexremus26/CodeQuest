# Text Captcha (`solvers/text.py`)

Pagina: https://2captcha.com/demo/text

## Cum arată CAPTCHA-ul

- O întrebare scrisă ca text simplu, centrată deasupra unui câmp de răspuns: „If tomorrow is Saturday, what day is today?”.
- Câmpul are placeholder-ul „Enter answer here...”, iar sub el sunt butoanele **Check** (plin) și **Reset** (contur).
- **Întrebarea nu se schimbă la reîncărcare.** Am încărcat pagina de 4 ori și de fiecare dată a apărut aceeași întrebare. Solverul nu se bazează pe asta: citește întrebarea de fiecare dată.
- Cum validează site-ul (testat într-un script de test, cu DOM): `Friday`, `friday`, `FRIDAY` și ` friday ` trec, deci nu contează majusculele și spațiile de la capete. `Friday.` **pică**, deci punctuația finală trebuie scoasă. Un răspuns greșit (`Thursday`) pică, așa cum era de așteptat.

## Abordare

1. **Câmpul de răspuns**: `grounder.locate_region(img, "text input field with placeholder 'Enter answer here...'")` (Qwen2.5-VL-3B).
2. **Citirea întrebării**: decupăm o bandă de 60px chiar deasupra câmpului, lărgită cu 300px în stânga și în dreapta ca să încapă și întrebările lungi. Adăugăm o margine albă de 40px (lecția de la Normal) și citim cu `grounder.ask(..., "Read the question written in this image...")`. Am ales un crop relativ la câmp în loc de `locate_region("question")` pentru că câmpul se găsește sigur. O descriere vagă ca „question text” ar putea prinde paragraful explicativ de deasupra.
3. **Răspunsul**: Ollama `qwen3:4b-instruct-2507-q4_K_M` prin `langchain_ollama.ChatOllama`, cu `temperature=0` și `num_predict=24`. Promptul de sistem cere doar răspunsul final, scurt. Exemplele few-shot sunt 4 perechi din `commonsense reasoning/logical_qa_pairs.csv` și 4 din `text‐based arithmetic/math_captcha_data.csv` (folderul are cratimă unicode U+2010). Perechile sunt alese cu seed fix și doar cu răspunsuri de cel mult 3 cuvinte.
4. **Normalizare**: păstrăm prima linie, scoatem prefixe de tipul „Answer:”, apoi ghilimelele și punctuația de la capete. Majusculele rămân neschimbate, pentru că site-ul nu ține cont de ele.
5. **Acțiune**: click pe centrul câmpului (coordonate de la grounder), `browser.type(răspuns)`, apoi `click_label(browser, grounder, "Check")`.

Nimic nu e hardcodat: întrebarea vine din pixeli, iar răspunsul vine de la LLM.

## Rezultate

`.venv/bin/python -m scripts.try_solver text solvers.text:TextSolver --n 5`

| Încercări | PASS | Timp mediu |
|---|---|---|
| 5 | **5/5** | 33.6 s (25–42 s) |

Întrebarea a fost citită exact („If tomorrow is Saturday, what day is today?”) la toate cele 5 încercări, iar răspunsul a fost `Friday`. Aproape tot timpul se duce pe 3 apeluri Qwen-VL (locate câmp, ask întrebare, locate Check). LLM-ul răspunde în aproximativ 1 s.

**Test de generalizare** (`runs/scratch_text/variants.py`, cod de test): înlocuim textul întrebării în DOM cu alte întrebări și rulăm citirea și LLM-ul din solver. Rezultat: **6/6 răspunsuri corecte**, aproximativ 7 s pe întrebare (citire și LLM).

| Întrebare substituită | Citită de Qwen-VL | Răspuns LLM |
|---|---|---|
| What is 12 plus 9? | exact | 21 |
| If yesterday was Monday, what day is tomorrow? | `If yesterday was Monday, what day is` (**trunchiată**) | Wednesday (corect, ghicit din context) |
| Which number is larger: 48 or 84? | exact | 84 |
| How many legs does a spider have? | exact | 8 |
| What is the opposite of hot? | exact | cold |
| (6 + 6) ÷ 2 = ? | `(6+6)÷2=?` | 6 |

Acest test nu trece prin verifier-ul site-ului: compară răspunsul cu un ground truth scris în scriptul de test.

## Limitări și riscuri

- Pagina demo are o singură întrebare, așa că 5/5 arată că lanțul funcționează pe ea, nu că modelul răspunde corect la orice întrebare. Întrebările de logică ambigue sau cu răspuns în formă liberă („the ground gets wet”) pot pica dacă formularea nu se potrivește exact.
- Qwen-VL poate omite ultimul cuvânt din întrebare (vezi testul de variante: „...what day is” fără „tomorrow”). De data asta LLM-ul a ghicit corect, dar o întrebare trunchiată poate duce la răspuns greșit. Un remediu posibil: două citiri, cu păstrarea celei mai lungi, sau o margine mai mare în dreapta.
- Banda de citire presupune că întrebarea ocupă un singur rând, în cel mult 60px deasupra câmpului. O întrebare pe 2+ rânduri ar fi tăiată. Remediul ar fi o bandă mai înaltă sau un `locate_region` pe întrebare.
- Timpul (~34 s) e dominat de grounder. S-ar putea scurta dacă butonul Check ar fi căutat doar pe un crop sub câmp.

## Schimbări cerute în cod comun

Niciuna. Dependențele (`langchain_ollama`, Ollama cu modelul `qwen3:4b-instruct-2507-q4_K_M`) sunt deja instalate.

## Înregistrare

```python
from solvers.text import TextSolver
register(TextSolver(grounder))
```
