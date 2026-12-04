# CodeQuest — prezentare ca site (scrollytelling)

Prezentare tehnică single-page pentru Code Quest 2026. Nouă „acte”
(cât nouă slide-uri), cu animații legate de scroll, diagrame și metrici reale.
Fără build step, fără framework: HTML + CSS + GSAP.

## Pornire

```bash
cd presentation
python3 -m http.server 8080
# http://localhost:8080
```

Poate fi deschis și cu `npx serve .` sau orice server static. GSAP 3.12.5 este
vendorit local în `assets/vendor/`, deci animațiile merg și offline. Fonturile
(Clash Display + Satoshi) vin de la Fontshare, cu fallback de sistem.

## Structură

```text
presentation/
├── index.html              # cele 9 secțiuni
├── assets/
│   ├── style.css           # tokens, layout, responsive, print, reduced-motion
│   ├── app.js              # GSAP ScrollTrigger, counters, pinned architecture
│   ├── ocr-curves.png      # curbele OCR pe etape
│   ├── architecture.html   # diagrama completă a echipei (link)
│   ├── favicon.svg
│   └── vendor/             # gsap.min.js + ScrollTrigger.min.js
└── README.md
```

## Cele 9 acte

1. **Hero** — specimen CAPTCHA citit live de OCR-ul nostru
2. **Verificare** — cursorul apasă „I'm not a robot”
3. **Arhitectură** — pinned; straturile se aprind pe scroll
4. **Pipeline** — o încercare, pas cu pas
5. **Modele** — ce am antrenat: YOLO live, EfficientNet + CRNN pe dataset
6. **OCR** — gap-ul de domeniu, date sintetice, TTA; curbele
7. **Grounding & solvers** — Qwen2.5-VL + matricea celor 8 tipuri
8. **Rezultate** — metrice, tabel de pass, încercare verificată
9. **Build** — etapele de dezvoltare, constrângeri, unelte

## Ce trebuie completat înainte de predare

- numele echipei (topbar)
- cifrele de pass din `runs/attempts.jsonl` în tabelul din Rezultate

## Design & motion

- **Paletă:** ink `#07100e`, paper `#e9efe9`, mint `#8af5c8`, cobalt `#4d5dff`,
  signal `#ff6a3d`, amber `#f2c36b`.
- **Tipografie:** Clash Display (titluri), Satoshi (text), mono pentru date.
- **Ideea:** pagina se comportă ca un scanner; hero-ul citește un specimen, iar
  secțiunile se dezvăluie prin wipe-uri, nu prin fade-up generic.
- ScrollTrigger: pinned architecture, pipeline line draw, counters, rail activ;
  titlurile de secțiune se deschid cu scroll (scrub), nu cu un reveal brusc.
- Două momente ludice: cursorul care bifează „I'm not a robot” în Verificare
  (cu buton „Reia animația”) și ștampila PASS care aterizează pe cardul de
  încercare din Rezultate.
- Trecerea între secțiunile deschise și cele închise e estompată cu un gradient,
  ca pagina să curgă, nu să se rupă în slide-uri.
- `prefers-reduced-motion` și lipsa JS sunt tratate: conținutul rămâne vizibil
  (bifa și ștampila apar direct în starea finală).
- Print stylesheet: fiecare secțiune devine pagină, util pentru PDF.

## Skill-uri folosite

- `anthropics/skills@frontend-design` — direcție vizuală
- `greensock/gsap-skills@gsap-scrolltrigger` — scroll choreography
- `vercel-labs/agent-skills@web-design-guidelines` — verificare UI
- deck-ul Slidev anterior e arhivat în `../presentation-slidev/`
