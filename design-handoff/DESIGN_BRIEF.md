# Design brief: Second Opinion (retinal OCT demo website)

Handed over by Sol to Astra (designer). Astra writes only inside `design-handoff/`. Do not modify existing project files, install dependencies, build a backend, or implement the application.

---

## 1. My requirements

**Project name:** Second Opinion: Retinal OCT Image Classification with Case-Based Explanation and Selective Abstention

**Project description:**
A third-year university team project (three students). It is a research and teaching prototype. It classifies retinal OCT scans (MedMNIST OCTMNIST: 28×28 greyscale, 4 classes: CNV, DME, DRUSEN, NORMAL). Three ideas make it more than a classifier:

1. **Case-based explanation.** The five most similar training scans are shown with their true labels.
2. **Selective abstention.** When evidence is weak, the system says DEFER TO CLINICIAN and gives the reason in words.
3. **Triage.** A simulated queue shows whether urgent cases are read sooner under priority ordering than in first-in-first-out order.

A benchmark grid compares models across OCT and five further MedMNIST datasets, with confusion matrices.

The website is the live demo. It is shown for 45 minutes, followed by an examiner's viva. It must run offline on a laptop, on CPU only. Footer copy today: "Research and teaching prototype. Not a diagnostic tool."

**Audience:** an academic examiner (technical), plus students and teachers. Not clinicians, not patients.
**Tone:** honest, precise, calm. The project is open about its limits.

**Design requirements**

*Scope*
- Redesign the landing page (`landing.html`, currently "About this project"). Keep its URL.
- Redesign the app (`index.html`) with three screens as tabs: Single case, Triage, Benchmark.
- Design the neighbour detail dialog (opens when a neighbour is clicked).
- Design every state for every screen: default, loading, empty, error, stub data, success, hover, focus, active, disabled.
- Design the Grad-CAM panel in its null state. The API currently returns `gradcam: null`.

*Must-show content, Screen 1: Single case*
- Thumbnail strip (from the API) and an upload control.
- The selected image, enlarged, with the caption "28×28 greyscale, enlarged for display".
- Predicted class and confidence. Probability for each of the 4 classes.
- Verdict banner: AUTO-REPORT or DEFER TO CLINICIAN, with the reason in words.
- Grad-CAM panel beside the neighbours, captioned: "The heat map shows where the model looked. It is not proof of its reasoning."
- Five retrieved training cases with true labels, each clickable. A neighbour whose label differs from the prediction carries the text marker "differs from prediction". Colour alone is not enough.
- A state for the disagreement example: neighbours clearly disagree with the model.

*Must-show content, Screen 2: Triage*
- A stream of test cases, with FIFO lane beside priority lane.
- Live stats: mean position of urgent cases, and the oldest waiting case with its age.
- When the ageing rule fires, an event line in words, for example: "Ageing rule: case 17 promoted after 40 steps."
- Controls: Start, Pause, Resume, Replay, Reset.

*Must-show content, Screen 3: Benchmark*
- Grid: models as rows, datasets as columns.
- Each cell shows mean ± standard deviation over 3 seeds, and its rank.
- Colour by rank within each dataset.
- Metric selector with four options: accuracy, AUC, macro-F1, balanced accuracy.
- Label: "n = 3 seeds".
- Click a cell to open that model's confusion matrix on that dataset.
- Empty state when no results file exists: "No results yet".
- Optional secondary slot for a critical difference diagram (see Open questions).

*Must-show content, Landing page, in order*
1. Hero: the title above, the one-sentence summary ("a retinal OCT classifier, built from scratch, that explains its answers by retrieving similar past cases and refuses to answer when it is unsure"), CTAs "Open the demo" and "See the method".
2. The problem: models that always answer, explain themselves with heat maps that are often wrong, and treat every case as equally urgent.
3. Method: retrieve, predict, abstain. One diagram.
4. Failures we show on purpose: four items, one sentence each. Template: "The model was trained on 28×28 images of N classes. Inside that world it is about X% right; outside it, it is guessing." Use placeholder tokens, never invented values.
5. Limitations, visible on the page (not behind a link).
6. Claims we never make (a box).
7. Results summary, with placeholder tokens for numbers.
8. Team, and a link to the AI-usage disclosure.
9. Footer: disclaimer and licence.

*Figure and caption rules*
- Images are chosen by a rule. Show the rule as caption text.
- Every chart or matrix has a caption slot for a written interpretation.
- Never display a number that did not come from the results file. Use placeholders such as `X.XX`.

**Accessibility: WCAG 2.2 AA**
- Text contrast at least 4.5:1. Non-text contrast at least 3:1 (chart bars, grid borders, focus rings).
- Colour is never the only signal. Verdicts carry text. Promoted queue items carry a label and weight, not only background. Heat-map cells print their values.
- Tabs follow the WAI-ARIA Authoring Practices tabs pattern: arrow keys, roving focus. The current site uses plain buttons, which this must fix.
- Skip link on the app page (the landing page already has one).
- Triage announcements are polite and event-based (promotion, ageing fired). Do not announce every 300 ms tick.
- Focus is never obscured by sticky bars (WCAG 2.4.11).
- Honour `prefers-reduced-motion` for all motion.
- Greyscale medical images keep pixelated rendering. The design makes no diagnostic-display claim.

**Responsive and projection**
- App minimum supported width: 768 px. Landing page must work at 375 px.
- Primary design targets: 1280×720 and 1920×1080 (projector). Use larger type in Triage and Benchmark for the back of a room.
- Breakpoints: 480, 720, 1024, 1280, 1536 px.

**Visual direction**
- Quiet research-instrument look. Data-forward, mostly neutral, one accent. Refine the existing navy and teal palette rather than replacing it.
- Flat surfaces, 1 px borders, minimal shadow.
- Radii: 4 px default, 8 px maximum. Pills only for small tags.
- Imagery: only the OCT thumbnails supplied by the API, plus simple diagrams.
- Avoid: gradients, glassmorphism, large rounded cards, generic SaaS hero sections with floating blobs, stock photos, emoji, icon fonts.
- Typography must work offline. Either the system font stack, or fonts bundled as local files under an open licence (SIL OFL). No CDN.
- Icons: inline SVG, one stroke set, 1.5–2 px stroke.
- Motion: 150–250 ms, ease-out. The only sustained motion is the triage lane movement.

**Colour starting point** (existing tokens in `frontend/style.css`; Astra finalises and documents contrast for every text/background pair)
- Navy `#0B2545`, navy-2 `#13315C`, background `#F7FAFC`, surface `#FFFFFF`, text `#0B2545`, muted text `#51606F`, border `#C3CBD9`.
- Accent teal `#0E7C86`, teal on dark `#7FD1D8`, amber `#F2A541`.
- Focus `#B45309`, error `#8F1D16`.
- Verdict AUTO: background `#E2F4E8`, text `#1E7A3C`. Verdict DEFER: background `#FDE7E3`, text `#B3261E`.
- Stub badge: background `#FFF3BF`, text `#5C4500`.
- Benchmark heat colour: sequential and perceptually uniform (viridis family). Not a rainbow scale.

**Copy rules**
- Never use: diagnose, detect, screen for disease, better than a clinician, ready for clinic, safety guarantee, proves the reasoning.
- Prefer: predicts, suggests, most similar training cases, abstains.
- Show the disclaimer on every screen that displays a verdict.
- Limitations text to show on the landing page: "28×28 destroys clinically relevant detail; these are educational prototypes, not validated for clinical use; retrieved neighbours show similarity, not causation; the neighbour 'second opinion' shares the model's own backbone so it is not statistically independent; softmax confidence is not calibrated; the triage simulation is synthetic; results come from the official splits with three seeds, so they describe those splits and not a distribution over splits."

---

## 2. Additional instructions

**Current state of the project (from the code survey)**
- Backend: Python FastAPI. Serves `frontend/` as static files at `/`.
- Frontend: plain HTML, CSS and JS. No framework, no build step, no package.json.
- Pages: `/` (`frontend/index.html`, three tabs) and `/landing.html`.
- API: `GET /api/health`, `GET /api/thumbnails`, `POST /api/predict`, `GET /api/triage`, `GET /api/metrics`, `GET /api/confusion?model&dataset`.
- Hash routes read by the app: `#single`, `#triage`, `#bench`. Keep them.
- Predictions, verdicts, neighbours and triage are currently stub data (`"stub": true`). The yellow STUB DATA badge starts hidden. Design the stub state as always visible when the API reports stub data.
- No trained model is loaded yet. `results/metrics.csv` and confusion JSON files do not exist yet. Design the empty states.
- Opened from disk (not served by FastAPI), the API calls fail. Design an error state that tells the user to start the local server.
- Existing mismatch to fix: the landing page says Grad-CAM appears beside results, but the app shows "Grad-CAM not wired yet."

**Constraints for implementation (the design must respect them)**
- Runs offline. No external URL in any asset. Test: runs with Wi-Fi off.
- Runs on CPU. The UI must not need a GPU.
- Plain HTML/CSS/JS. No React, no build step, no new dependencies.
- Keep the API contract and the hash routes unchanged.
- The backend self-check (`Backend/app/test_website.py`) must still pass.

**Design references**
- medmnist.com: dataset-first layout, licence and citation visible, limits stated honestly. Reference for the benchmark screen.
- poloclub.github.io/transformer-explainer: browser-only, step-by-step walkthrough for learners. Reference for the method section.
- pair-code.github.io/what-if-tool: probing a model on a dataset. Reference for neighbour inspection.
- WAI-ARIA Authoring Practices, tabs pattern.
- Avoid generic SaaS landing-page templates.

**Defaults I have applied** (Astra designs to these; change only if the team says otherwise)
- Landing page: rebuild the existing `landing.html` in place. Same URL.
- Verdict labels are exactly "AUTO-REPORT" and "DEFER TO CLINICIAN", as the team plan requires. The reason text sits beside each label.
- Confidence shown = maximum softmax probability, labelled "model confidence (not calibrated)".
- Benchmark rank colour is computed per dataset. Default metric: macro-F1. The other three metrics are selectable.
- Triage "live" = replay of the test stream at 300 ms steps, with Start, Pause, Resume, Reset.
- Grad-CAM panel includes a slot for an occlusion check (confidence before and after hiding the highlighted region). The check is not built yet; the slot is.

**Open questions for the team** (designed with the defaults above)
1. What does AUTO-REPORT mean? It can read as an automatic clinical action, which conflicts with the rule "claims we never make." Wording may change.
2. Demo slot length and the presentation laptop's screen size.
3. Does the critical difference diagram appear on the website, or only in the slides? Design an optional slot either way.
4. Full names of the team members, for the credits.

---

## 3. Deliverables

Inside `design-handoff/`, in this structure:

```
design-handoff/
├── README.md             index of this handoff, how to open the prototypes
├── DESIGN_SPEC.md        per-screen layout, dimensions, behaviour, links to screens/
├── DESIGN_SYSTEM.md      palette with hex and contrast ratios, type scale, spacing, radii, borders, shadows, icons, components and states, breakpoints
├── USER_FLOWS.md         landing to demo, single-case flow, triage flow, benchmark flow, error flows
├── COMPONENTS.md         each component with variants and states
├── ANIMATIONS.md         triggers, durations, easing, reduced-motion fallbacks
├── IMPLEMENTATION_PROMPT.md   self-contained prompt for Sol or Sonnet (see below)
├── DESIGN_BRIEF.md       this file
├── screens/              PNG of each state listed below, desktop and mobile
├── prototypes/           standalone HTML: triage-queue.html, single-case.html (static, offline, open by double-click)
└── assets/               logo.svg, favicon.svg, method-diagram.svg, icons.svg
```

**Screens to render (PNG)**
- Landing: desktop, mobile 375 px.
- Single case: default; stub badge visible; DEFER verdict; AUTO verdict; disagreement example; Grad-CAM null state; neighbour dialog open; API-unreachable error.
- Triage: idle; running; ageing rule just fired; empty.
- Benchmark: with results; no results yet; confusion-matrix panel open.

**Method.** Build the screens as HTML/CSS in `prototypes/`, then screenshot them to `screens/`. This keeps the mockups directly implementable in the plain-HTML stack.

**IMPLEMENTATION_PROMPT.md must:**
- Name the files to change: `frontend/index.html`, `frontend/app.js`, `frontend/style.css`, `frontend/landing.html`, `frontend/landing.js`.
- Forbid changes to `Backend/` and to the API contract.
- Reference every file in `screens/`, `prototypes/` and `assets/` by path.
- State the offline, CPU-only and no-build constraints.
- Require the backend self-check to pass.
- Be readable without this conversation.

**Order of work**
1. Colour tokens, and the three app-screen layouts plus the landing skeleton.
2. All states and the neighbour dialog.
3. Prototypes and screenshots.
4. Documentation and the implementation prompt.
5. Self-check against this brief (see below).

**Timing.** The team's website skeleton starts on Day 4 of the team plan. Calendar dates are not yet set, so treat items 1 and 2 above as the urgent deliverables.

**Self-check before finishing**
- Every must-show item in section 1 appears in a screen.
- Every text/background pair in DESIGN_SYSTEM.md has a documented contrast ratio.
- IMPLEMENTATION_PROMPT.md references every file in screens/, prototypes/ and assets/.
- No external URL, CDN or web font in any deliverable.
- No claim from the "never make" list appears in any copy.
