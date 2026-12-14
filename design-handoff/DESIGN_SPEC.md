# Design specification

Second Opinion is an academic, offline demo for examiners, teachers and students. Keep /landing.html and the app route / with #single, #triage and #bench. The static references use the same terminology and separate HTML mockups so they open from disk.

## Shell and desktop hierarchy

The 56 px navy masthead holds the mark, brand and local navigation. Below it, the app tab rail is 48 px high on white with a teal underline on the selected tab. Nothing is sticky. Content begins 18 px below the rail. Each screen opens with a deep-ink header. A Georgia title and summary occupy the left column, a contextual vector drawing sits at the right, and a third column holds the stub badge when applicable. Header padding ranges from 16 to 29 px vertically. Text stays in its own column at 768 px. Use a 1440 px cap, 40 px desktop gutters at 1280 and 16 px compact gutters. Card gaps are 12 px, growing to 16 px at 1536. Footer and verdict surfaces carry the prototype disclaimer. The health stub flag is visible near the screen heading as soon as it is known. Scope simulation status explicitly when displaying actual benchmark results alongside simulated app features.

## Landing

The masthead is 60 px high on desktop and 54 px on mobile. Centre the title in a full-width optical contour illustration. Set Second upright and Opinion in italic Georgia. Place the full technical subtitle, required summary and two actions below it. Keep the title as selectable HTML. The backdrop is a decorative rendering of layered optical paths; give it an empty alt attribute. The evidence figure in the following section uses an actual OCTMNIST image.

On desktop use a hero height of 70vh bounded to 480–740 px. The artwork fills the field. At 720–1023 px enlarge the artwork horizontally to 155% with a centred crop and limit the summary to 42ch. Below 720 px use a 460 px minimum height, cover-fit at 47% horizontal position and 16 px gutters. Follow the prototype for exact type scaling and crop. The three direct demo links form one rail immediately below the hero. At 375 px the short destination labels and arrows fit on one line.

| Section | Composition and behaviour |
|---|---|
| The problem | Three ruled explanations opposite the real scan, its true label and file-order selection caption. Stack the two columns on mobile. |
| The method | One dark three-part figure. Each stage pairs an editable schematic with an action and a sentence. Stack the stages on mobile. Keep the shared-features interpretation below. |
| Failures | Four named examples in a two-column reading order, one column on mobile. The measured-accuracy template stays beneath the examples. |
| Limitations | Use a cool paper field with seven visible, ruled statements. |
| Claims | A bordered teal-wash box contains the scope statement. |
| Results | Three ruled metric slots with tabular figures, written interpretation and a benchmark link. |
| Team and footer | Large team credit on navy, local disclosure link, then the educational disclaimer, citation and licences. |

The disclosure opens a local fragment with the recorded project log entries. Refresh those entries from Backend/docs/ai_usage.md when implementing the served page.

[Desktop](screens/landing-default-desktop-1280.png) · [Projector](screens/landing-default-projector-1920.png) · [Mobile](screens/landing-default-mobile-375.png)

## Single case

Place a full-width source card first. Ten thumbnail controls show the first two examples per class, then blank square and seeded noise. The strip scrolls internally when needed. Put Upload image in the source header. The selected tile has a teal border, filled background and pressed state, independent of focus.

On success, use a full-width verdict above the prediction and evidence. Keep the reason in words and the disclaimer within the same region. Below it, a 1:1.7 grid holds the selected scan on a dark lightbox and the prediction on white. The scan uses 37% of its inner grid, capped at 150 px. At compact widths use an 84 px scan and 1:1.5 panel columns. Report the top probability as the stated uncalibrated confidence and show the four class scores with printed percentages and bars.

The next row uses 2:1 columns. Five equal neighbour tiles with true labels sit on the left. Grad-CAM and the occlusion slot sit alongside on the right. A solid-text mismatch marker appears inside each differing tile. The disagreement state also includes a tally above the strip. Preserve the dark grayscale images, with pixelated nearest-neighbour display. The null Grad-CAM panel shows an in-place unavailable callout, the required caption and the reserved confidence-before/after slot. Add no fabricated overlay.

Use a native modal with a 580 px max width and 16 px minimum viewport inset. A 168 px image sits beside the case index, true class, selected prediction and distance. Display the disagreement marker when applicable. Close button and Escape return focus to the opening tile. In the error state, show the local-server command, keep an ordinary Retry control and remove misleading stale output.

| State | Desktop reference |
|---|---|
| Default | [Unselected example strip](screens/single-case-default-desktop-1280.png) |
| Stub | [Selected stub case](screens/single-case-stub-desktop-1280.png) |
| DEFER | [Small score gap](screens/single-case-defer-desktop-1280.png) |
| AUTO | [Agreement and margin](screens/single-case-auto-desktop-1280.png) |
| Disagreement | [Neighbour labels conflict](screens/single-case-disagreement-desktop-1280.png) |
| Grad-CAM null | [Unavailable overlay with a reserved occlusion slot](screens/single-case-gradcam-desktop-1280.png) |
| Dialog | [Training case details](screens/single-case-dialog-desktop-1280.png) |
| Server unavailable | [Local server action](screens/single-case-error-desktop-1280.png) |

## Triage

Use one action bar, one event row and two equal lanes at all supported widths. Give FIFO a navy header and Priority a deep-teal header. The headings identify the ordering in words. A divided two-column stats band sits immediately below each header. Use large serif values for live statistics. Source the same seeded stream for both lanes. Within the lanes show the current mean urgent position, the oldest ID and age in steps, the case read this step and ordered waiting rows. Each waiting row is at least 40 px tall. The waiting-list region scrolls at roughly five rows and preserves the user’s scroll position. Meaningful data sits above the scrolling region for projection. Ties in priority preserve arrival order. A promoted item keeps its written label, weight and heavier outline. The event strip carries the last promotion until a subsequent event or Reset. Announce meaningful event changes via a status region. Use the actual parameters and step values returned in the payload.

The primary button changes between Start, Pause, Resume and Replay as a single focused control. Reset clears the state, leaves both queues ready and returns focus to Start. Empty disables run and Reset. See the state conditions in [COMPONENTS.md](COMPONENTS.md).

- [Idle](screens/triage-queue-idle-desktop-1280.png) · [Running](screens/triage-queue-running-desktop-1280.png) · [Ageing fired](screens/triage-queue-ageing-desktop-1280.png) · [Empty](screens/triage-queue-empty-desktop-1280.png)

## Benchmark

Keep the metric selector, seed label and textual rank legend above the comparison. Default to macro-F1. Use a semantic table with models on rows and datasets on columns, padding of about 5 px and a 138 px model column (98 px compact). Cells are at least 57 px tall, increasing to 67 px at projector widths. A ruled header and pale model-name column anchor the dense table. A selected cell has a solid inset outline and keyboard focus has a dashed inset outline. Each eligible cell prints the selected mean, SD and rank. Rank across available values independently in each dataset and give exact ties their average rank. Benchmarks can be sparse. Missing cells get plain text, no colour and no matrix action; allow a matrix for populated cells and handle its unavailable response inside the panel. Use a labelled scroll region if additional columns overflow.

The demo fixtures show placeholders for every measured number and illustrative ranking colours. The live backend currently returns metric means and counts. It has no SD field or seed-level rows in the response. Show SD as X.XX or “unavailable” until data is supplied in a frontend-readable official artefact already available to the project. Avoid a three-seed claim for partial rows. The optional CD diagram is a slot. Show the figure in the app only after the team supplies an approved local asset and interpretation. Otherwise omit the optional region from the served page.

The matrix is an inline panel below the table. Show model and dataset, true classes on rows, predictions on columns, the recorded seed, and printed counts. Move focus to the heading on open and restore it to the initiating cell on close. Give the figure its own interpretation. If the benchmark file is missing or has no eligible rows, display “No results yet”.

- [Results layout](screens/benchmark-results-desktop-1280.png) · [No results](screens/benchmark-empty-desktop-1280.png) · [Confusion matrix panel](screens/benchmark-matrix-desktop-1280.png)

## Copy and figure checks

Source the image-selection caption from the real sampling rule. Source each chart or matrix caption from its computation or saved interpretation. Use visible placeholders for pending numbers and preserve the disclaimer. The demo vocabulary describes predictions, similarity and decisions to abstain. Keep AUTO-REPORT as specified pending team discussion. It describes the research prototype accepting its own output.

For additional state fixtures and all PNG sizes see [README.md](README.md).

## Motion presentation

[Interactive source](prototypes/presentation.html) · [Projection film](assets/second-opinion-film.mp4)

Play film in the landing masthead opens a 16:9 stage. Use 56 px horizontal safe margins, a 54 px top and bottom band with 12 px outer padding, and a 588 px middle region on the 1280 × 720 master. Fit inside the available viewport above the always reachable timeline. Source export uses the whole frame. Preserve the chapter label, scoped status, teaching disclaimer and data credit. Centre small viewports and allow the controls to wrap independently. The presenter panel is a native modal up to 740 px wide with internal scrolling.

Maintain one shared case across chapters 2–5. Default to test-4, first CNV in file order. Retain the case selection rule under the input. Show the five saved labels with agreement words for predictions. Uploaded images use a separate pixel comparison until a model response exists. For a tie show the actual counts. Always replace the scan with the input in a saved response. Keep the triage segment explicitly simulated. The film report summarises one dataset, four models per page, arithmetic means and actual seed counts. The detailed Benchmark grid remains a separate view.
