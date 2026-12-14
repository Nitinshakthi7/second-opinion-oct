# Implement the Second Opinion frontend

You are implementing the approved design for **Second Opinion: Retinal OCT Image Classification with Case-Based Explanation and Selective Abstention**. It is an academic demo for a 45-minute session and viva. It demonstrates one retinal OCT case, case-based explanation and selective abstention, a synthetic triage replay, and a benchmark across MedMNIST datasets. Implement the pages while keeping the existing runtime contract.

## Scope

Edit only these five project files:

- `frontend/index.html`
- `frontend/app.js`
- `frontend/style.css`
- `frontend/landing.html`
- `frontend/landing.js`

Do not modify anything in `Backend/` or change any endpoint, payload, response shape, result path, dataset rule or hash route. Use plain HTML, CSS and JavaScript. No framework, no install, no build, no CDN, no external fonts or assets, and no GPU-dependent UI. Preserve offline same-origin local operation with Wi-Fi off. Keep `/landing.html`, `/`, `#single`, `#triage` and `#bench`.

Read `design-handoff/DESIGN_BRIEF.md`, `DESIGN_SPEC.md`, `DESIGN_SYSTEM.md`, `COMPONENTS.md`, `USER_FLOWS.md` and `ANIMATIONS.md` within the handoff. Match the HTML and PNG references below. Prototype-only fixture data and state-query logic are examples to read when implementing real states. Use backend responses for the live interface. Retain the website’s safe text-insertion behavior for payload text and validate expected local or data image sources.

## Implement in order

### 1. Shell, landing and accessibility

- Use the navy and teal tokens, projection type and documented contrast pairs. Add a skip link on both pages. Show focus, hover, pressed, selected and disabled states. Apply all five breakpoints and honour reduced motion.
- Reproduce the full-bleed optical hero with its centred upright/italic title and direct links into the three demo tabs. Place the real CNV sample alongside the problem statement. Use the three illustrated method plates, four named failure examples, ruled limitations, visible claims box, results and credits. Match the portrait crop and tablet crop in the prototype.
- The app uses a different schematic in each screen heading. Single case places the enlarged scan on a dark field. Triage pairs a navy FIFO lane with a deep-teal priority lane. Benchmark uses solid selection and dashed keyboard focus. Include the app restyling and every state in the implementation.
- Preserve the five-file implementation scope by copying the supplied WebP data URI from the landing prototype into landing.html. Embed the SVG geometry or image data URIs in the relevant HTML. The editable sources are listed below. The hero is decorative. Populate scan evidence from real API fields. Keep motion local and brief using ANIMATIONS.md, including reduced motion and the 300 ms replay cadence.

- Use APG tabs semantics in the app. Keep one selected tab and one focusable tab. Arrow Left/Right wraps, Home/End jumps, Enter/Space activates, and Tab moves into the selected panel. Update browser history and handle back and forward. Give tab panels stable accessible names. Avoid sticky bars that mask focus.
- In landing order, show the full title, required sentence, Open the demo and See the method; the three problems; the retrieve/predict/abstain diagram; four deliberate failure examples with the brief’s N/X template; all seven limitations; the claims box; the results summary; team and AI-usage disclosure; disclaimer and dataset licence. Use the local disclosure text in a fragment target derived from `Backend/docs/ai_usage.md` because the existing static mount serves frontend files only. Use the initials in the mockup until the team supplies full names.
- Keep the dataset choice caption; use the first CNV sample from the existing thumbnail service when real data are present. If only the synthetic source is available use honest provenance or omit the image area and retain the hero copy. Keep the hero useful while the sample is loading or unavailable. Keep figures readable at 375 px and the app at 768 px minimum. Never substitute internet imagery.
- Include the case and triage stub badge whenever known API status reports stub data. If the benchmark displays real results while health reports a stub, label which services are simulated without labelling the measurements as stub. Keep a normal neutral state and an actionable local-server error.

### 2. Single case

- Fetch `GET /api/health` and `GET /api/thumbnails`. Use `stub` and `data_source` for label and provenance. Preserve thumbnail order, label and IDs. Display the exact sampling rule: the first two test images per class in file order, plus a blank square and seeded noise.
- Keep upload via `POST /api/predict` with the existing JSON object containing `image` as a data URL. Retain input type/size guidance, 400 and 413 handling and local-service recovery. Retain focus and ignore superseded responses if the input changes rapidly.
- Render `input_image`, `label`, `confidence`, `probs`, `verdict`, `reason`, `gradcam` and `neighbours`. The enlarged image caption is “28×28 greyscale, enlarged for display”. Show confidence as maximum softmax with “model confidence (not calibrated)”. Show printed probabilities in class order CNV, DME, DRUSEN, NORMAL. Preserve AUTO-REPORT and DEFER TO CLINICIAN exactly, with the API reason and disclaimer.
- Show five true-labelled neighbours with the written “differs from prediction” marker where applicable. Highlight a majority disagreement in words. Preserve each training index, distance and image in the modal. Use a native modal, accessible name, close/Escape, contained focus and restoration. Preserve the image selection rule and acknowledge simulated retrieval when applicable.
- Put Grad-CAM beside the neighbours. Null shows “Heat map unavailable” with the exact caption “The heat map shows where the model looked. It is not proof of its reasoning.” Keep the intended occlusion slots before/after. Display an actual overlay only where the payload supplies one. Keep all greyscale scan surfaces pixelated.

### 3. Triage

- Consume `GET /api/triage` with the existing `stub`, `params`, `steps` and `summary`. Replay the same step in both lanes on a 300 ms cadence. Display current mean position of urgent cases and each oldest ID/age from the waiting queue and stats. Show case read at this step, waiting order and the queue rule. Idle, running, paused, completed, empty, loading and error each have distinct treatment.
- Keep the primary button node for Start, Pause, Resume and Replay. Reset clears step and event, then restores focus to Start. Stop it when leaving the panel or completing; resume at the next unplayed step. The priority lane shows text Promoted and current Weight.
- Compare each visible queued case’s priority with its previous priority or initial weight to identify increases. Derive waiting age from the stream’s arrival step, currently the ID. When a threshold was crossed, print “Ageing rule: case {ID} promoted after {age} steps.” If a case is served exactly at the threshold, only announce it when the saved step and rule provide sufficient evidence. Announce meaningful replay and promotion events politely. Do not announce every frame. Use actual simulation settings; the prototype’s first event is case 2 after 15 steps.

### 4. Benchmark

- Read `GET /api/metrics`. Use only its eligible results. Show “No results yet” for absent results or zero eligible rows. Distinguish malformed results from missing results. The saved result file is `Backend/results/metrics.csv` (presented as `results/metrics.csv` relative to Backend).
- Model rows, dataset columns. Start on Macro-F1 (`macro_f1`), and support Accuracy (`acc`), AUC (`auc`) and Balanced accuracy (`balanced_acc`). Preserve header and table semantics and a readable rank legend. Compute rank separately for each dataset and selected metric; exclude missing scores, average the occupied ranks for exact ties, and always print rank. Use supplied 3-seed data for mean ± SD and label “n = 3 seeds”. Label partial counts truthfully. Current API cells expose means and `n_seeds` only. Retain the provided mean with an explicit unavailable SD or X.XX marker until supplied via an approved local results artefact. Do not calculate standard deviation from a rounded mean or add any endpoint.
- A populated cell calls the existing `GET /api/confusion?model&dataset` using encoded query values. Render saved `seed`, `classes` and `matrix` in an inline panel. True rows, predicted columns, printed counts, own colour semantics and an interpretation caption. Include loading, missing and general error states. Preserve selection and restore focus when closed. Ignore requests superseded by a new cell or metric.
- Use the optional critical difference slot only with a local figure and interpretation approved by the team. Keep the interpretation slot on every chart, matrix and metric figure. Unknown measurements remain visibly pending.

### 5. Presentation mode

Add the masthead **Play film** control to landing. Keep the hero Open the demo action pointing to /#single. Port the nine-chapter player into the landing document as a separate full-window view controlled from landing.js. Reuse style.css with scoped selectors. Leave the three app routes untouched. Return focus to Play film on exit. Read the exact timeline in ANIMATIONS.md and use the interactive source below. Only the explicit presentation mode has sustained film motion. Include chapter hold, speaker notes, scrubbing, keyboard navigation, full screen and reduced motion. Do not substitute a looping background video.

Use the same-origin prediction route for a chosen image. Read the returned input, scores, true-labelled neighbours, verdict and reason atomically. When a case changes, invalidate pending responses. Never bind the example scores to a new upload. Preserve the stub label when reported by health or the response. The 40-scan pixel comparison is a disk-only teaching aid in the design reference. Keep it out of the model path. A missing predictor produces a recovery message. Benchmark data and case inference are independent. Use the production metrics endpoint for report means and seed counts. A missing file leaves the report pending. Retain saved response and CSV import for offline rehearsal. Escape imported text and never execute content from files. Retain standalone export for trusted de-identified cases with explicit user action and privacy copy.

### 6. Regression and acceptance

- From `Backend/`, run `python -m app.test_website` and require “website self-check OK”. The baseline test checks some existing strings literally; retain the exact source forms below in the relevant files. The prior Grad-CAM string may be a nearby compatibility comment because the visible wording follows the design brief.
  - `frontend/index.html`: “Research and teaching prototype. Not a diagnostic tool.” and “STUB DATA: not a model output.”
  - `frontend/app.js`: “Grad-CAM shows where the model's gradients are large. It is not proof of the model's reasoning.” and “The most similar training cases by the model's own features, with their true labels. They do not prove why the model answered.”
  - `frontend/landing.html`: disclaimer, “Claims we never make” and “Limitations”.
  - `frontend/style.css`: `prefers-reduced-motion`.
- There is a literal URL scan in the self-check. Use the supplied SVG geometry inline in HTML without an xmlns literal and put the favicon in a local data URL. Keep browser requests restricted to local endpoints. Test with Wi-Fi off, on CPU, at 1280×720 and 1920×1080, at landing 375 px and app 768 px. Exercise keyboard tabs, dialog, skip links, focus restoration, reduced motion, each error, both verdicts, stub visibility, ageing and metric selection.
- Compare to the capture for every covered state. Remove build-time fixture logic from the production frontend. Keep wording precise and honour the brief’s copy restrictions. Do not expand scope to resolve unavailable measurements or models.

## Review manifest

### Prototypes

- `design-handoff/prototypes/landing.html`
- `design-handoff/prototypes/presentation.html` — editable reference for the player, case import and report
- `design-handoff/prototypes/single-case.html`
- `design-handoff/prototypes/triage-queue.html`
- `design-handoff/prototypes/benchmark.html`

### Artwork and editable sources

- `design-handoff/assets/logo.svg`
- `design-handoff/assets/favicon.svg`
- `design-handoff/assets/method-diagram.svg`
- `design-handoff/assets/icons.svg`
- `design-handoff/assets/optical-section.webp` — hero backdrop
- `design-handoff/assets/case-retrieval.svg` — Single case and Retrieve
- `design-handoff/assets/class-scores.svg` — Predict
- `design-handoff/assets/abstention-rule.svg` — Abstain
- `design-handoff/assets/queue-order.svg` — Triage
- `design-handoff/assets/benchmark-grid.svg` — Benchmark

- `design-handoff/assets/second-opinion-film.mp4` — projection backup and motion timing reference
- `design-handoff/assets/motion-preview.mp4` — offline review recording of the four prototypes. Use it to compare timing and triggers during implementation.

### PNGs

- `design-handoff/screens/landing-default-desktop-1280.png`
- `design-handoff/screens/landing-default-projector-1920.png`
- `design-handoff/screens/landing-default-mobile-375.png`
- `design-handoff/screens/single-case-default-desktop-1280.png`
- `design-handoff/screens/single-case-default-projector-1920.png`
- `design-handoff/screens/single-case-default-compact-768.png`
- `design-handoff/screens/single-case-stub-desktop-1280.png`
- `design-handoff/screens/single-case-stub-projector-1920.png`
- `design-handoff/screens/single-case-stub-compact-768.png`
- `design-handoff/screens/single-case-defer-desktop-1280.png`
- `design-handoff/screens/single-case-defer-projector-1920.png`
- `design-handoff/screens/single-case-defer-compact-768.png`
- `design-handoff/screens/single-case-auto-desktop-1280.png`
- `design-handoff/screens/single-case-auto-projector-1920.png`
- `design-handoff/screens/single-case-auto-compact-768.png`
- `design-handoff/screens/single-case-disagreement-desktop-1280.png`
- `design-handoff/screens/single-case-disagreement-projector-1920.png`
- `design-handoff/screens/single-case-disagreement-compact-768.png`
- `design-handoff/screens/single-case-gradcam-desktop-1280.png`
- `design-handoff/screens/single-case-gradcam-projector-1920.png`
- `design-handoff/screens/single-case-gradcam-compact-768.png`
- `design-handoff/screens/single-case-dialog-desktop-1280.png`
- `design-handoff/screens/single-case-dialog-projector-1920.png`
- `design-handoff/screens/single-case-dialog-compact-768.png`
- `design-handoff/screens/single-case-error-desktop-1280.png`
- `design-handoff/screens/single-case-error-projector-1920.png`
- `design-handoff/screens/single-case-error-compact-768.png`
- `design-handoff/screens/triage-queue-idle-desktop-1280.png`
- `design-handoff/screens/triage-queue-idle-projector-1920.png`
- `design-handoff/screens/triage-queue-idle-compact-768.png`
- `design-handoff/screens/triage-queue-running-desktop-1280.png`
- `design-handoff/screens/triage-queue-running-projector-1920.png`
- `design-handoff/screens/triage-queue-running-compact-768.png`
- `design-handoff/screens/triage-queue-ageing-desktop-1280.png`
- `design-handoff/screens/triage-queue-ageing-projector-1920.png`
- `design-handoff/screens/triage-queue-ageing-compact-768.png`
- `design-handoff/screens/triage-queue-empty-desktop-1280.png`
- `design-handoff/screens/triage-queue-empty-projector-1920.png`
- `design-handoff/screens/triage-queue-empty-compact-768.png`
- `design-handoff/screens/benchmark-results-desktop-1280.png`
- `design-handoff/screens/benchmark-results-projector-1920.png`
- `design-handoff/screens/benchmark-results-compact-768.png`
- `design-handoff/screens/benchmark-empty-desktop-1280.png`
- `design-handoff/screens/benchmark-empty-projector-1920.png`
- `design-handoff/screens/benchmark-empty-compact-768.png`
- `design-handoff/screens/benchmark-matrix-desktop-1280.png`
- `design-handoff/screens/benchmark-matrix-projector-1920.png`
- `design-handoff/screens/benchmark-matrix-compact-768.png`
