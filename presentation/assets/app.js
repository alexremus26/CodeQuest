/* CodeQuest — scroll choreography
   One throughline: the page behaves like a scanner reading a specimen.
   Motion is scroll-linked or load-once, never decorative loops. */

(function () {
  "use strict";

  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const hasGsap = typeof window.gsap !== "undefined" && typeof window.ScrollTrigger !== "undefined";

  if (!hasGsap || reduceMotion) {
    document.body.classList.add("no-motion");
    return;
  }

  gsap.registerPlugin(ScrollTrigger);

  /* ---------- helpers ---------- */

  const count = (el) => {
    const target = parseFloat(el.dataset.count);
    const decimals = parseInt(el.dataset.decimals || "0", 10);
    if (Number.isNaN(target)) return;
    const state = { value: 0 };
    gsap.to(state, {
      value: target,
      duration: 1.15,
      ease: "power2.out",
      scrollTrigger: { trigger: el, start: "top 88%", once: true },
      onUpdate: () => {
        el.textContent = state.value.toFixed(decimals);
      },
    });
  };

  const revealBatch = (selector, vars) => {
    const targets = gsap.utils.toArray(selector);
    if (!targets.length) return;
    ScrollTrigger.batch(targets, {
      start: "top 88%",
      once: true,
      onEnter: (batch) => gsap.from(batch, { ...vars, stagger: vars.stagger || 0.06 }),
    });
  };

  /* ---------- counters ---------- */

  gsap.utils.toArray("[data-count]").forEach((el) => {
    el.textContent = "0";
    count(el);
  });

  /* ---------- hero load sequence ---------- */

  const hero = gsap.timeline({ defaults: { ease: "expo.out" } });
  hero
    .from(".topbar", { y: -14, opacity: 0, duration: 0.7 })
    .from(
      ".hero__title span",
      { yPercent: 118, opacity: 0, duration: 1.1, stagger: 0.08 },
      "-=0.45"
    )
    .from(".hero__lede", { y: 16, opacity: 0, duration: 0.8 }, "-=0.65")
    .from(".hero__actions a", { y: 10, opacity: 0, duration: 0.6, stagger: 0.08 }, "-=0.6")
    .from(".specimen", { x: 54, opacity: 0, rotate: 2.4, duration: 1.15 }, "-=1.1")
    .from(".scroll-cue", { opacity: 0, duration: 0.6 }, "-=0.4");

  const scan = gsap.timeline({ delay: 0.85 });
  scan
    .fromTo(
      ".captcha__scan",
      { top: "-4%" },
      { top: "104%", duration: 1.15, ease: "power2.inOut" }
    )
    .from(
      ".captcha__boxes i",
      {
        opacity: 0,
        scaleX: 0,
        transformOrigin: "0 50%",
        duration: 0.28,
        stagger: 0.09,
      },
      "-=0.92"
    )
    .to(
      ".captcha__readout",
      { width: "5.75ch", duration: 0.55, ease: "steps(5)" },
      "-=0.15"
    )
    .to(".captcha__pass", { opacity: 1, duration: 0.2 }, "-=0.05");

  /* ---------- verify: cursor walks in, clicks, waits ---------- */

  const robotCard = document.querySelector(".robot__card");
  if (robotCard) {
    const cursor = robotCard.querySelector(".robot__cursor");
    const box = robotCard.querySelector(".robot__check");
    const tick = robotCard.querySelector(".robot__tick path");
    const ripple = robotCard.querySelector(".robot__ripple");
    const clickTag = robotCard.querySelector(".robot__click");
    const replay = document.querySelector(".verify__replay");

    if (cursor && box && tick && ripple && clickTag) {
      const tickLength = tick.getTotalLength();

      const boxX = () => box.offsetLeft + box.offsetWidth / 2 - 3;
      const boxY = () => box.offsetTop + box.offsetHeight / 2 - 3;
      const startX = () => robotCard.clientWidth - 46;
      const startY = () => robotCard.clientHeight - 38;

      const robotTl = gsap.timeline({
        scrollTrigger: { trigger: robotCard, start: "top 65%", once: true },
        defaults: { ease: "power3.inOut" },
      });

      robotTl
        .add(() => {
          robotCard.classList.remove("is-checking", "is-done");
        }, 0)
        .set(
          tick,
          { strokeDasharray: tickLength, strokeDashoffset: tickLength, opacity: 1 },
          0
        )
        .set(clickTag, { opacity: 0, y: 4 }, 0)
        .set(cursor, { x: startX, y: startY, opacity: 0, scale: 0.8 })
        .to(cursor, { opacity: 1, scale: 1, duration: 0.3, ease: "power2.out" })
        .to(cursor, {
          x: () => boxX() + 62,
          y: () => boxY() - 30,
          duration: 0.55,
          ease: "power2.out",
        })
        .to(cursor, { x: boxX, y: boxY, duration: 0.45 })
        .to(cursor, { scale: 0.64, duration: 0.1, ease: "power2.in" })
        .addLabel("click")
        .add(() => robotCard.classList.add("is-checking"))
        .to(
          clickTag,
          { opacity: 1, y: -4, duration: 0.16, ease: "power2.out" },
          "click"
        )
        .to(
          clickTag,
          { opacity: 0, y: -12, duration: 0.3, ease: "power2.in" },
          "click+=0.5"
        )
        .to(
          box,
          { scale: 0.9, duration: 0.1, yoyo: true, repeat: 1, ease: "power1.inOut" },
          "click"
        )
        .to(
          ripple,
          { scale: 1.9, opacity: 0.6, duration: 0.4, ease: "power2.out" },
          "<"
        )
        .to(ripple, { opacity: 0, duration: 0.3 }, ">-0.1")
        .to(tick, { strokeDashoffset: 0, duration: 0.35, ease: "power2.out" }, "<")
        .to(cursor, { scale: 1, duration: 0.2, ease: "back.out(2)" }, "<")
        .to({}, { duration: 0.85 }, "click+=0.15")
        .add(() => {
          robotCard.classList.remove("is-checking");
          robotCard.classList.add("is-done");
        }, "click+=1.0")
        .to(
          cursor,
          {
            x: startX,
            y: startY,
            opacity: 0,
            duration: 0.7,
            ease: "power3.in",
          },
          "click+=1.0"
        );

      if (replay) {
        replay.addEventListener("click", () => robotTl.restart());
      }
    }
  }

  /* ---------- attempt card: stamp lands ---------- */

  const attempt = document.querySelector("[data-attempt]");
  if (attempt) {
    const stamp = attempt.querySelector(".attempt__stamp");
    const attemptTl = gsap.timeline({
      scrollTrigger: { trigger: attempt, start: "top 84%", once: true },
    });
    attemptTl
      .from(attempt, { y: 26, opacity: 0, duration: 0.75, ease: "power3.out" })
      .fromTo(
        stamp,
        { scale: 1.8, rotate: -16, opacity: 0 },
        {
          scale: 1,
          rotate: -8,
          opacity: 1,
          duration: 0.5,
          ease: "back.out(1.8)",
        },
        "-=0.2"
      );
  }

  /* ---------- section headings: mask wipe ---------- */

  gsap.utils.toArray(".section-head h2").forEach((heading) => {
    gsap.fromTo(
      heading,
      { clipPath: "inset(0 100% 0 0)" },
      {
        clipPath: "inset(0 0% 0 0)",
        ease: "none",
        scrollTrigger: {
          trigger: heading,
          start: "top 92%",
          end: "top 58%",
          scrub: 0.6,
        },
      }
    );
  });

  gsap.utils.toArray(".section-head .lede").forEach((lede) => {
    gsap.from(lede, {
      y: 16,
      opacity: 0,
      duration: 0.8,
      ease: "power3.out",
      scrollTrigger: { trigger: lede, start: "top 88%", once: true },
    });
  });

  /* ---------- varied reveals ---------- */

  gsap.utils.toArray(".ledger__row").forEach((row) => {
    gsap.from(row, {
      x: -22,
      opacity: 0,
      duration: 0.8,
      ease: "power3.out",
      scrollTrigger: { trigger: row, start: "top 86%", once: true },
    });
  });

  revealBatch(".solver", { x: -12, opacity: 0, duration: 0.55 });
  revealBatch(".timeline li", { x: -12, opacity: 0, duration: 0.55 });
  revealBatch(".bench tbody tr", { opacity: 0, duration: 0.5 });
  revealBatch(".ocr__metrics > div", { y: 14, opacity: 0, duration: 0.55 });

  gsap.utils.toArray(".note, .qwen, .ocr__gap, .ocr__fix, .build__facts").forEach((el) => {
    gsap.from(el, {
      y: 18,
      opacity: 0,
      duration: 0.8,
      ease: "power3.out",
      scrollTrigger: { trigger: el, start: "top 86%", once: true },
    });
  });

  /* ---------- chart curtain ---------- */

  gsap.utils.toArray("[data-wipe]").forEach((el) => {
    gsap.fromTo(
      el,
      { clipPath: "inset(0 100% 0 0)" },
      {
        clipPath: "inset(0 0% 0 0)",
        duration: 1.15,
        ease: "power3.inOut",
        scrollTrigger: { trigger: el, start: "top 82%", once: true },
      }
    );
  });

  /* ---------- pipeline line draw ---------- */

  const pipePath = document.querySelector(".pipe__line path");
  if (pipePath) {
    const length = pipePath.getTotalLength();
    gsap.set(pipePath, {
      strokeDasharray: length,
      strokeDashoffset: length,
    });
    gsap.to(pipePath, {
      strokeDashoffset: 0,
      ease: "none",
      scrollTrigger: {
        trigger: ".pipe",
        start: "top 70%",
        end: "bottom 58%",
        scrub: true,
      },
    });
  }

  /* ---------- pinned architecture ---------- */

  const steps = gsap.utils.toArray(".arch__steps li");
  const layers = gsap.utils.toArray(".arch__stack .layer");

  const setActiveLayer = (index) => {
    steps.forEach((el, i) => el.classList.toggle("is-live", i === index));
    layers.forEach((el, i) => el.classList.toggle("is-live", i === index));
  };

  const mm = gsap.matchMedia();
  mm.add("(min-width: 981px)", () => {
    const trigger = ScrollTrigger.create({
      trigger: ".arch__pin",
      start: "top top",
      end: "+=175%",
      pin: true,
      scrub: true,
      onUpdate: (self) => {
        const index = Math.min(steps.length - 1, Math.floor(self.progress * steps.length));
        setActiveLayer(index);
      },
    });
    return () => trigger.kill();
  });

  /* ---------- rail + progress ---------- */

  const railLinks = gsap.utils.toArray(".rail a");
  const sections = gsap.utils.toArray("main section[id]");

  sections.forEach((section) => {
    ScrollTrigger.create({
      trigger: section,
      start: "top center",
      end: "bottom center",
      onToggle: (self) => {
        if (!self.isActive) return;
        railLinks.forEach((link) => {
          const active = link.dataset.section === section.id;
          link.classList.toggle("is-active", active);
          link.setAttribute("aria-current", active ? "true" : "false");
        });
      },
    });
  });

  const progressBar = document.querySelector(".progress span");
  if (progressBar) {
    ScrollTrigger.create({
      start: 0,
      end: "max",
      onUpdate: (self) => {
        gsap.set(progressBar, { scaleX: self.progress });
      },
    });
  }

  /* ---------- keep pinned layout honest on resize ---------- */

  window.addEventListener("load", () => ScrollTrigger.refresh());
})();
