# Second Opinion design handoff

## Present the project

Open [presentation.html](prototypes/presentation.html) and press **Play**, or choose **Play film** on [landing.html](prototypes/landing.html). The [72-second silent MP4](assets/second-opinion-film.mp4) is a fixed 1080p backup for projection. Speak over it. Use the HTML for case changes and questions.

- **Space** plays or pauses when focus is on the stage or Play. Use the arrows to step through chapters and **F** for full screen. The timeline scrubs. In **Notes**, turn on **Pause at the end of each chapter** to control the pace. Notes also opens the four detailed mockups.
- **Try an image** offers eight examples. Start with test-4 and compare test-7. Both are labelled CNV in the test data. The stub returns different verdicts. Its scores and choice of neighbours are simulated.
- **Choose image** accepts a de-identified PNG or JPEG up to 5 MiB. From disk it compares greyscale pixels against the 40 distinct training scans in those examples. The five closest scans are sorted by squared pixel distance, then training index. It shows label counts and no model verdict. Browser resizing may differ from the model preprocessing.
- **Results → Load metrics.csv → View report** shows measurements from the training file. Select the dataset and group of up to four models. The default is OCTMNIST if present. New results never change a case prediction.
- **Try an image → Load case JSON** accepts a complete response from the project's existing prediction route, including its own image. A new case replaces the previous scan and evidence together. Keep the stub flag accurate. Only use trusted files and de-identified data.
- **Notes → Save updated presentation** exports a standalone HTML copy with the current prediction and all imported runs. It includes the scan and training images. Pixel-only previews cannot be exported. The four detailed pages are separate mockups. Keep the saved copy beside them to use their links. The original file and MP4 stay unchanged.

## Updating after training

The current predictor deliberately returns simulated values. Weights or a metrics CSV alone cannot answer an image. After your team connects its trained model to the existing predictor, the same HTML can load a saved response. A local same-origin copy also exposes **Run local predictor** after choosing an image. Only that action sends an upload to the loopback project server. The current server mounts the frontend folder, so opening the handoff from disk uses the offline path.

For a one-off case without moving frontend files, the following optional command runs the project's existing prediction function from a terminal in the Backend folder. It opens a file picker and saves a new JSON next to the prototype. Close the picker to cancel. The output remains marked as a stub while the project uses the simulated predictor.

```powershell
python -B -c "from tkinter import Tk,filedialog; import base64,json,mimetypes,uuid; from pathlib import Path; from app.main import predict_route; Tk().withdraw(); f=filedialog.askopenfilename(filetypes=[('OCT','*.png *.jpg *.jpeg')]); f or exit(); p=Path(f); u='data:'+mimetypes.guess_type(f)[0]+';base64,'+base64.b64encode(p.read_bytes()).decode(); r=predict_route({'image':u}); out=Path('../design-handoff/prototypes')/('case-'+uuid.uuid4().hex[:8]+'.json'); out.write_text(json.dumps(r),encoding='utf8'); print(out,'stub',r['stub'])"
```

Sol can also embed one JSON response in `savedCase` and the raw CSV in `savedRuns` inside a copy of the HTML. Keep the examples separate. Use the export button for automatic escaping. For a fresh film render open the updated HTML with `?film=1`, wait for the embedded images to decode, and capture the stage at 1920 × 1080. Call `seek(frame / 24)` for frames 0 through 1727, waiting for paint each time. Encode in H.264 with a 24 fps time base. The MP4 in this folder records the original demo case and pending benchmark.

## Explore the website

All five HTML prototypes open offline. **Open the demo** on the landing page opens Single case. The original four detailed pages show saved design states and remain independent of the presentation imports.

[Watch the motion preview](assets/motion-preview.mp4) for a captioned recording of the landing entrance, case selection, neighbour dialog, triage replay and benchmark matrix.

## Visual direction

The landing page borrows the centred typography of Moooi, the upright/italic contrast in Unseen Studio and Pitch’s direct route from introduction to action. The optical artwork leaves a dark reading area in the middle. The three links below it take the examiner directly to the demo screens. Each screen has a distinct diagram and uses the same typography and status colours.

| Artwork | Use |
|---|---|
| [Optical section](assets/optical-section.webp) | Original generated contour illustration, 1600 × 900 WebP. Decorative. |
| [Case retrieval](assets/case-retrieval.svg) | A query linked to five training plates. Single case and Retrieve. |
| [Class scores](assets/class-scores.svg) and [abstention rule](assets/abstention-rule.svg) | The Predict and Abstain stages of the method figure. |
| [Queue order](assets/queue-order.svg) | Side-by-side orderings linked by four paths. Triage. |
| [Benchmark grid](assets/benchmark-grid.svg) | Three comparison planes and one highlighted cell. Benchmark. |

The diagrams carry no measured scores. The enlarged OCT example and retrieved cases retain their source labels and sampling captions.

## Files

| File | Contents |
|---|---|
| [DESIGN_BRIEF.md](DESIGN_BRIEF.md) | Original design brief |
| [DESIGN_SPEC.md](DESIGN_SPEC.md) | Layouts, dimensions, behaviours and screen references |
| [DESIGN_SYSTEM.md](DESIGN_SYSTEM.md) | Tokens, typography, responsive rules and contrast audit |
| [COMPONENTS.md](COMPONENTS.md) | Components and state coverage |
| [USER_FLOWS.md](USER_FLOWS.md) | Navigation, interaction and recovery paths |
| [ANIMATIONS.md](ANIMATIONS.md) | Motion and reduced-motion behaviour |
| [IMPLEMENTATION_PROMPT.md](IMPLEMENTATION_PROMPT.md) | Paste-ready instructions and complete asset manifest |
| [logo.svg](assets/logo.svg) · [favicon.svg](assets/favicon.svg) · [method-diagram.svg](assets/method-diagram.svg) · [icons.svg](assets/icons.svg) | Editable artwork and stroke icons |

## Preview states

Add the matching query to the HTML filename in the address bar. The default Benchmark preview reflects the current absence of results. Use the results variant to see the completed layout with placeholder values.

| Page | Default | Other ?state= values |
|---|---|---|
| [Landing](prototypes/landing.html) | Main landing sequence and pending results | loading, empty, error, stub, success |
| [Single case](prototypes/single-case.html) | Example strip and no selected case | stub, defer, auto, disagreement, gradcam, dialog, error, loading, empty, success |
| [Triage](prototypes/triage-queue.html) | Idle lane comparison | running, ageing, empty, loading, error, paused, finished |
| [Benchmark](prototypes/benchmark.html) | No results yet | results, matrix, loading, error, matrix-error, matrix-loading |

For example, [open the disagreement state](prototypes/single-case.html?state=disagreement) or [freeze the ageing event](prototypes/triage-queue.html?state=ageing&capture=1). The optional capture flag holds replay on the selected frame. The prototype links between tabs are local. The disclosure opens inside the offline preview and includes the two entries recorded in the project log.

The Single case and Triage examples capture output from the existing local stub functions. OCT images are from the local API’s MedMNIST test and training splits. Score, distance and queue examples are simulated payload values. Benchmark results and matrix counts are visibly marked as placeholders.

## PNG review

Widths are in pixels. The compact app views use the brief’s 768 px minimum. The 375 px mobile view is for the landing page.

| Screen and state | Desktop | Projector | Compact / mobile |
|---|---:|---:|---:|
| Landing · default | [1280](screens/landing-default-desktop-1280.png) | [1920](screens/landing-default-projector-1920.png) | [375](screens/landing-default-mobile-375.png) |
| Single case · default | [1280](screens/single-case-default-desktop-1280.png) | [1920](screens/single-case-default-projector-1920.png) | [768](screens/single-case-default-compact-768.png) |
| Single case · stub | [1280](screens/single-case-stub-desktop-1280.png) | [1920](screens/single-case-stub-projector-1920.png) | [768](screens/single-case-stub-compact-768.png) |
| Single case · defer | [1280](screens/single-case-defer-desktop-1280.png) | [1920](screens/single-case-defer-projector-1920.png) | [768](screens/single-case-defer-compact-768.png) |
| Single case · auto | [1280](screens/single-case-auto-desktop-1280.png) | [1920](screens/single-case-auto-projector-1920.png) | [768](screens/single-case-auto-compact-768.png) |
| Single case · disagreement | [1280](screens/single-case-disagreement-desktop-1280.png) | [1920](screens/single-case-disagreement-projector-1920.png) | [768](screens/single-case-disagreement-compact-768.png) |
| Single case · gradcam | [1280](screens/single-case-gradcam-desktop-1280.png) | [1920](screens/single-case-gradcam-projector-1920.png) | [768](screens/single-case-gradcam-compact-768.png) |
| Single case · dialog | [1280](screens/single-case-dialog-desktop-1280.png) | [1920](screens/single-case-dialog-projector-1920.png) | [768](screens/single-case-dialog-compact-768.png) |
| Single case · error | [1280](screens/single-case-error-desktop-1280.png) | [1920](screens/single-case-error-projector-1920.png) | [768](screens/single-case-error-compact-768.png) |
| Triage · idle | [1280](screens/triage-queue-idle-desktop-1280.png) | [1920](screens/triage-queue-idle-projector-1920.png) | [768](screens/triage-queue-idle-compact-768.png) |
| Triage · running | [1280](screens/triage-queue-running-desktop-1280.png) | [1920](screens/triage-queue-running-projector-1920.png) | [768](screens/triage-queue-running-compact-768.png) |
| Triage · ageing | [1280](screens/triage-queue-ageing-desktop-1280.png) | [1920](screens/triage-queue-ageing-projector-1920.png) | [768](screens/triage-queue-ageing-compact-768.png) |
| Triage · empty | [1280](screens/triage-queue-empty-desktop-1280.png) | [1920](screens/triage-queue-empty-projector-1920.png) | [768](screens/triage-queue-empty-compact-768.png) |
| Benchmark · results | [1280](screens/benchmark-results-desktop-1280.png) | [1920](screens/benchmark-results-projector-1920.png) | [768](screens/benchmark-results-compact-768.png) |
| Benchmark · empty | [1280](screens/benchmark-empty-desktop-1280.png) | [1920](screens/benchmark-empty-projector-1920.png) | [768](screens/benchmark-empty-compact-768.png) |
| Benchmark · matrix | [1280](screens/benchmark-matrix-desktop-1280.png) | [1920](screens/benchmark-matrix-projector-1920.png) | [768](screens/benchmark-matrix-compact-768.png) |

The landing and overflow views include the content below the fold. The dialog images capture the viewport with the modal open.

## Team decisions

The prototypes keep AUTO-REPORT as briefed. Team credits use the initials recorded in the project plan. PathMNIST is the sixth illustrative dataset based on the plan’s options. Runtime names come from the results payload. The critical difference chart is an optional slot pending the team’s decision and source figure. The current API lacks SD; until sourced data is available, use a visibly unavailable value with the mean.

## Self-check

- **Presentation checked.** Nine chapters, both stub outcomes, image processing, rejected corrupt input, case JSON import, seed filtering, duplicate replacement, report paging, chapter holds and saved-copy reopening were exercised. Real trained inference remains unavailable. The exported H.264 film has 1,728 frames at 24 fps.

- **Motion passed.** The hero settles once, chapter entrances trigger on entry, and the actual scan stays fixed. The landing and case visuals remain visible with animations disabled under reduced motion.

- **Screen coverage passed.** The landing figures and content order, Single case evidence and both verdicts, Triage replay and promotion, and Benchmark grid and confusion panel appear in the HTML and 48 rendered PNGs. Extra loading, paused, error and completion states are available in the preview queries.
- **Contrast passed.** The design system records ratios for each text pair and the meaningful non-text boundaries and focus cues. The compact views use the same token pairs.
- **Manifest passed.** The implementation prompt lists all 65 PNG, HTML, SVG, WebP and MP4 files by exact relative path. Handoff links resolve to existing files.
- **Offline and copy passed.** The HTML and SVG sources request no external resources or fonts, and the rendered prototypes made no external requests. The SVG namespace is a format identifier. The supplied brief is preserved verbatim. Rendered copy makes no prohibited claim.
- **Interaction smoke checks passed.** Verified tab roving focus, neighbour dialog focus and restoration, triage control transitions and confusion panel focus. The repository’s backend website self-check returned “website self-check OK”. The redesign changes are confined to the handoff.
