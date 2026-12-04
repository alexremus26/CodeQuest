"""Comandă UNIVERSALĂ: rulează agentul pe ORICE site cu CAPTCHA.

  screenshot → detect familie → capability → verificare (pagina s-a schimbat / mesaj succes)

Human-in-the-loop: dacă apare o poartă anti-bot (ex. Cloudflare), TU o treci (ești om), apoi Enter.

    python -m scripts.solve https://2captcha.com/demo/       # pornește direct
    python -m scripts.solve https://neal.fun/not-a-robot/ --gate   # pauză ca să treci tu Cloudflare
    python -m scripts.solve https://2captcha.com/demo/normal
    python -m scripts.solve https://orice-site.com --steps 8
"""
import argparse

from browser.session import Browser
from scripts.gpu_lock import gpu_lock

URL = "https://neal.fun/not-a-robot/"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url", nargs="?", default=URL)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--gate", action="store_true", help="așteaptă Enter: ca să treci tu o poartă anti-bot (ex. neal.fun)")
    a = ap.parse_args()
    print("Încarc modelele...", flush=True)
    with gpu_lock():
        from agent.universal import UniversalAgent
        from grounding.qwen_vl import QwenGrounder
        g = QwenGrounder()
        with Browser(headless=False) as b:
            b.goto(a.url)
            if a.gate:
                input("\n>>> Treci de poarta anti-bot, apoi Enter...")
            log = UniversalAgent(b, g).run(max_steps=a.steps)
            print("\nRezultat:")
            for i, s in enumerate(log, 1):
                print(f"  {i}. {s}")
            print(f"\n{sum('avansat' in s for s in log)}/{len(log)} provocări trecute")
            input("\n>>> Enter ca să închizi...")


if __name__ == "__main__":
    main()
