# CodeQuest — deck tehnic (Slidev)

Schelet de prezentare pentru AI Agent Hackathon 2026. Slide-urile sunt în
**Markdown** (`slides.md`), cu diagrame Mermaid, cod, imagini și note de
prezentator.

## Pornire

```bash
cd presentation
npm install
npm run dev          # http://localhost:3030
```

Necesită **Node.js ≥ 22.22.0** (Slidev 53).

## Comenzi

```bash
npm run dev          # dev server, hot reload
npm run build        # SPA static în dist/
npm run export       # PDF (necesită playwright-chromium)
```

Pentru export:

```bash
npm i -D playwright-chromium
npm run export                 # slides-export.pdf
npm run export -- --format pptx
```

## Structură

```text
presentation/
├── slides.md          # TOATE slide-urile (editează aici)
├── style.css          # accent, cover, metric cards, imagini
├── public/
│   ├── architecture.png       # screenshot din docs/architecture.html
│   ├── ocr-real-curves.png    # curbele OCR pe etape
│   └── ocr-classic-curves.png
├── package.json
└── .gitignore
```

Imaginile din `public/` se referă în Markdown ca `/nume.png`.

## Ce trebuie completat

- **Slide 1**: numele echipei.
- **Slide 11 (Solvers)**: statusul real al fiecărui solver.
- **Slide 13 (Rezultate)**: cifrele finale din `runs/attempts.jsonl`.
- **Slide 14 (Demo)**: eventual screenshot de backup.

## Prezentator

| Taste | Acțiune |
|---|---|
| `p` | presenter mode (notes + timer) |
| `o` | overview (toate slide-urile) |
| `g` | go to slide |
| `d` | dark mode |
| `←` / `→` | navigare |

Notele de prezentator sunt comentariile `<!-- ... -->` din `slides.md`.

## Regenerare imagini

Curbele OCR:

```bash
cp ../docs/ocr_real_learning_curves.png public/ocr-real-curves.png
cp ../docs/ocr_learning_curves.png public/ocr-classic-curves.png
```

Arhitectura (screenshot din pagina HTML):

```bash
python - <<'PY'
from playwright.sync_api import sync_playwright
from pathlib import Path
src = Path("../docs/architecture.html").resolve().as_uri()
with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=2)
    page.goto(src); page.wait_for_timeout(2500)
    page.screenshot(path="public/architecture.png", full_page=True)
    b.close()
PY
```

## Structura deck-ului

1. Cover
2. Ce veți vedea
3. Problema
4. Arhitectura pe straturi (Mermaid)
5. Arhitectura completă (imagine)
6. Starea pe componente
7. Pipeline-ul unei încercări
8. Detector + clasificator
9. OCR — de la dataset la real
10. OCR — rezultate + curbe
11. Grounding Qwen2.5-VL
12. Solvers
13. Orchestrator + verifier
14. Rezultate 2captcha
15. Demo live
16. Engineering & constrângeri
17. Limitări & next
18. Mulțumim

## Note

- Skill-ul Slidev instalat de `npx skills add slidevjs/slidev@slidev` are
  avertisment Snyk **HIGH** pe skills.sh — e ghid pentru aplicația oficială
  Slidev; verifică înainte de a-l folosi în alte contexte.
- `node_modules/`, `dist/`, `.slidev/` și PDF-urile sunt ignorate local.
