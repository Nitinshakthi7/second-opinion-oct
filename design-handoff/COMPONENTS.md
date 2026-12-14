# Components and states

Components share the colour, typography and geometry in [DESIGN_SYSTEM.md](DESIGN_SYSTEM.md). An active control under the pointer and a selected control have independent treatments.

## Interaction components

| Component | Default and variants | Hover / focus / pressed / disabled |
|---|---|---|
| Brand and section links | Local anchors, dark masthead or deep-teal inline links | Underline becomes prominent; visible light or dark focus outline; native activation; omit unavailable destination links |
| Primary / secondary button | Teal with white ink, or white with dark ink and control rule. Dark hero uses pale teal fill. | Teal wash or deep teal on hover; run normal focus style; active darkens fill or strengthens border; disabled is quiet with muted text |
| File input trigger | Upload image with stroke icon, native file chooser | Normal button states; disable only while file control itself is busy or unavailable |
| App tabs | Three roles, labelled panels, selected background and underline | White/tab hover to quiet; focus remains inset; selected underline persists; no disabled tabs |
| Example tile | Pixelated thumbnail, true label or blank/noise name | Teal wash, 3 px focus, stronger inset border on pressed/selected; disabled during initial loading only if unavailable |
| Training neighbour | True label, optional mismatch marker, opens dialog | Same teal wash and focus as sample; press opens dialog; no button for missing image data |
| Metric select | Native four-option select, labelled, macro-F1 default | Strong border and focus; browser handles popup; disabled while results load or are absent |
| Benchmark cell | Numerical value, SD, printed rank, within-column ramp fill | Underline on hover/active; dashed inset focus ring; solid inset selected border; missing value renders text with no action |
| Focusable scroll region | Narrow example strip, lane list or benchmark table wrapper when needed | Name the region; keep gutter around child focus styles; preserve scroll position where possible |

## Display components

| Component | Variants and required content |
|---|---|
| Stub / neutral tag | STUB DATA only for applicable simulated API output. Neutral tags label readiness, fixture values or seed count. |
| Verdict | AUTO-REPORT green, DEFER TO CLINICIAN red. Keep label, reason and disclaimer together. |
| Probability figure | Four labelled rows, explicit percentages, consistent scale and caption; placeholder with busy semantics while loading |
| Optical hero | Full-bleed optical illustration, centred HTML title and two actions. The image is decorative and the heading works with images disabled. |
| Demo destinations | Three adjacent links. Each pairs a destination with a short description and arrow. At mobile width show the destination and arrow. |
| Specimen figure | The problem section pairs the first CNV scan with a fixed registration frame, true label and selection rule. |
| Screen heading | Deep-ink plate with title, summary and the corresponding case, queue or benchmark schematic. Service status has its own space. |
| Scan and source caption | Enlarged square greyscale image with nearest-neighbour rendering and provenance rule |
| Grad-CAM panel | Unavailable state, available overlay slot, loading or failure message within panel, required caption. Occlusion check waits for values. |
| Modal | Closed, open with selected case, and optional unavailable details if record is incomplete. Close/Escape and focus restoration. |
| Queue lanes | Equal-width panels. FIFO uses navy, Priority uses deep teal. Each has a title and written queue rule. Keep explicit titles and large stats. |
| Queue state and row | Ready/running/paused/complete/empty. Case ID, label, optional Urgent, priority weight and Promoted with heavier border. |
| Queue stats and event | Mean urgent position, oldest case ID + steps, case read on each step. Missing values use an em dash, and empty lanes have independent text. Event line names real promotions. |
| Result/empty/error notice | Neutral heading plus explanatory text; error has red rule and a Retry button only where meaningful. |
| Matrix | Inline labelled region with close affordance. Loading, missing or present; annotate counts and have a caption. |
| Critical difference slot | Empty/hidden until a local asset and reviewed caption exist. |
| Landing results summary | Pending placeholders, loading, empty, error, stub demo disclosure, results-ready frame. Keep results-source caption. |
| Claims / limitations | Plain visible text. Claims box uses teal left rule and ordinary sentence case. |

## Screen state coverage

| Screen | Default | Loading | Empty | Error | Stub | Success |
|---|---|---|---|---|---|---|
| Landing | Hero and pending results | Results panel busy | No results yet | Results unavailable | Simulated demo callout, measured results reserved | Visible sourced result slots |
| Single case | Select example or upload | Source and result busy, actions gated as needed | No examples; allow upload | API recovery or local validation error | Yellow tag and deterministic simulated output | AUTO/DEFER, mismatch, Grad-CAM null, inspectable details |
| Triage | Ready, no frames drawn | Stream message, busy | No stream, controls disabled | Recovery message | Simulation badge in loaded states | Running, promoted, paused, finished, Replay |
| Benchmark | Macro-F1; no results on current project | Busy message and disabled selector | No results yet | Benchmark or matrix failure | Stub scope disclosed only for simulated app services; results layout fixture has explicit placeholders | Grid and matrix with sourced data or absent-field indicator |

Hover, keyboard focus, pressed/selected and disabled styles are defined in the prototype CSS across pages. Use the prototype’s browser query states to exercise data and service variants.

## Presentation controls

- **Transport** uses native buttons, chapter select, elapsed clock and labelled range. States include cover, playing, paused, held, end and replay. Disable previous and next at their respective limits. Pause when hidden.
- **Case picker** includes eight saved cases, image input, saved response input and a loopback-only predictor action. Expose busy, unreadable, invalid payload, service error and success text. Require one input and five training images at 28 × 28, four valid scores and a reason. Keep imported names as text.
- **Report picker** accepts a project CSV up to 5 MiB. Filter size 28 and fraction 1, replace repeated model/dataset/seed rows with the last row and reject incomplete score sets. Render four means and the count of unique seeds. Missing data uses dashes. Keep a clear action and dataset and page selectors.
- **Notes** gives one cue per chapter, a hold checkbox, links back to the detailed pages and explicit HTML export. Exclude pixel-only uploads. An export contains the imported images and results. The film remains unchanged.
