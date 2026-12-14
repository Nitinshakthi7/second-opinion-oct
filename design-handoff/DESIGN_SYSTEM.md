# Design system

The visual language pairs a layered research landing with a legible instrument interface. Large serif headings, a framed specimen and dark section breaks establish hierarchy. Use one teal accent for structure and action. Green, red and amber identify explicit statuses. The benchmark has its own ordered data scale. Surfaces are flat with crisp rules.

## Colour tokens

| Token | Hex | Use |
|---|---|---|
| Optical ink / display mint | #031923 / #B8E6E4 | Hero fallback, app headings and demo rail / italic hero word |
| Navy | #0B2545 | Default text, masthead, method chapter, lane headers, matrix outline |
| Navy 2 | #13315C | Specimen field, method nodes and dark hover surface |
| Paper / white | #F7FAFC / #FFFFFF | Canvas / content |
| Muted / dark muted | #51606F / #D3E0EE | Secondary text on light / navy surfaces |
| Separator / control rule | #C3CBD9 / #748497 | Decorative divider / meaningful boundary |
| Quiet | #EDF3F7 | Empty regions, lane header, disabled controls |
| Teal / deep teal | #0E7C86 / #0B6570 | Accent and primary fill / link and hover |
| Teal on dark / teal wash | #7FD1D8 / #E3F3F4 | Dark links and outlines / selected rows and controls |
| Focus / amber | #B45309 / #F2A541 | Light focus outline / reserved dark signal |
| AUTO ink / fill | #196633 / #E2F4E8 | Verdict label and boundary / surface |
| DEFER ink / fill | #A6271D / #FDE7E3 | Verdict, mismatch and boundary / surface |
| Error | #8F1D16 | Error heading and boundary on DEFER fill |
| Stub ink / fill | #5C4500 / #FFF3BF | Stub and promoted rows |
| Viridis-family ramp A–E | #31688E, #20777C, #35B779, #90D743, #FDE725 | Five ordered lightness bands with foregrounds below |

## Contrast audit

Ratios use WCAG sRGB relative luminance, rounded to two decimals. Each background column lists the intended pair and ratio. Body text, small text and control labels meet 4.5:1 in these assignments.

| Foreground | Allowed background and ratio |
|---|---|
| Navy | Paper 14.68, white 15.39, quiet 13.75, teal wash 13.48, AUTO fill 13.44, DEFER fill 12.98, teal on dark 8.80 |
| White | Navy 15.39, navy 2 12.95, teal 4.95, deep teal 6.75, rank A 6.00, rank B 5.26 |
| Muted | Paper 6.16, white 6.46, quiet 5.77, teal wash 5.65 |
| Dark muted | Navy 11.48, navy 2 9.66 |
| Teal on dark | Navy 8.80, navy 2 7.41 |
| Deep teal | Paper 6.44, white 6.75, quiet 6.03 |
| AUTO ink | AUTO fill 6.13 |
| DEFER ink | DEFER fill 6.05, paper 6.84, white 7.17, teal wash 6.28 |
| Error ink | DEFER fill 7.52 |
| Stub ink | Stub fill 8.16 |
| White, dark muted, display mint and teal on dark | Optical ink 17.99, 13.42, 13.26, 10.29 respectively |
| Navy data ink | Rank C 6.01, rank D 8.78, rank E 12.19 |

| Non-text cue | Contrast or use |
|---|---|
| Strong rule | Paper 3.65, white 3.83, quiet 3.42, teal wash 3.35 |
| Teal bar, selection rule and arrow | Paper 4.72, white 4.95, quiet 4.42, teal wash 4.33, navy 3.11 |
| Light-surface focus | Focus on paper 4.79, white 5.02, quiet 4.49, teal wash 4.40, DEFER fill 4.24, AUTO fill 4.39, stub fill 4.50 |
| Dark-surface focus | Teal on dark against navy 8.80 and navy 2 7.41 |
| Heat-cell focus | Dual inset marks use the cell’s audited text/heat pair. The surrounding navy grid outline contrasts 15.39 with white. |
| State boundaries | Verdict, stub and error rules use their audited ink/fill pairs. |
| Quiet separator | 1.56 on paper and 1.63 on white. Use for decoration only. The stronger rule defines input, lane, track and matrix boundaries. |
| Decorative instrument grid | Teal on dark at 25% opacity. It carries no data or interaction and sits behind the specimen. |
| Optional dark amber indicator | Navy 7.50, navy 2 6.31, accompanied by a text label. |

For the photographic-style contour artwork, a pixel audit of the areas beneath the title, italic word, subtitle and summary gave minimum ratios of 18.92, 13.53, 18.27 and 13.63 respectively across eight responsive viewport samples from 375 to 1920 px. Keep the supplied crop, aspect behaviour and text positions together. Solid-colour controls use the ratios in the table.

The ramp progresses from blue through teal/green to yellow with increasing lightness. At runtime map better within-column ranks to the lighter end. Always print rank, mean and SD, including an unavailable token when a value is absent. Confusion matrix intensity means count, with a caption and numbers in cells. Give it a separate legend if measured. Forced-colour mode keeps value labels and visible selected/focused borders.

## Type, spacing and geometry

| Token | Specification |
|---|---|
| Text face | System UI, Segoe UI, sans-serif |
| Display face | Georgia, Times New Roman, serif in regular weight for the brand, main titles, landing sections, prediction label and key statistics. |
| Identifiers | Cascadia Mono, Consolas, monospace. Use tabular numerals for numeric comparisons. |
| Body / note / tag | 15/22.5, 13/18, 12/18 px. 11 px allowed only for compact benchmark rank qualifiers. |
| App H1 | Georgia regular, clamp from 42 to 79 px at 4.6vw, .99 line height |
| Section labels | App panels 19-23 px in UI sans. Queue lane labels 29 px and landing section titles 28-44 px in display serif. |
| Projection | Triage statistics 24–26 px, case labels 17 px, Benchmark dataset and model headers 15 px, cell values 17 px |
| Landing hero | Upright and italic Georgia. Title 73–150 px on desktop, 52–76 px on mobile. Subtitle 16–25 px. Lead 14–19 px. |
| Spacing | 4, 8, 12, 16, 24, 32, 48 px base. Use 1–3 px optical offsets only for borders and icon alignment. |
| Shape | 4 px default, 8 px dialog cap; pill radius for short status and seed tags only |
| Stroke and depth | 1 px panels and controls, 2–4 px status highlights, 3 px focus. Dialog alone uses 0 8px 24px navy at 15% opacity. |
| Icons | Inline SVG, 24 px viewBox, 16–20 px drawn size, 1.75 px stroke, round caps and joins. Text labels stay visible. |
| Controls | Buttons and selects ≥40 px tall, example tiles ≥44 px, skip link high contrast. 3 px focus outline with a 3 px gutter or an inset treatment. |

## Breakpoints

| Width | Layout |
|---|---|
| 375–479 | Landing single column, condensed navigation, compact hero buttons and vertical method diagram |
| 480–719 | Landing single column, one-row CTAs where they fit |
| 720–1023 | Centred landing hero with a wider optical crop. The problem section splits. App starts at 768 px, with 16 px gutters, 12 px cards and a scrollable example strip. |
| 1024–1279 | Full app two-column grids with 24 px gutters, full-size image and 16 px cards |
| 1280–1535 | 40 px gutters, larger screen titles, queue statistics and table values |
| 1536+ | 1440 px app cap and 1280 px landing cap, 16 px inter-panel gaps, projected headings and figures |

Use the variants in [COMPONENTS.md](COMPONENTS.md), durations in [ANIMATIONS.md](ANIMATIONS.md) and layout dimensions in [DESIGN_SPEC.md](DESIGN_SPEC.md).

## Film palette and type

Use this separate palette only inside the presentation. The stage uses Arial 700–800, 74–155 px for main statements, 25–34 px for explanations and Consolas 16–20 px for annotation on the 1280 × 720 master. Scale the master uniformly. Keep native player controls at 14–15 px or larger. The 48 px grid is decorative. Its maximum opacity is 9.4% on dark or paper and 6.5% on orange.

| Pair | Solid contrast | Conservative contrast over the grid |
|---|---:|---:|
| Paper #F7F4EC on ink #08131F or reverse | 17.01 | 13.57 on dark, 14.03 on paper |
| Signal #FF6738 on ink or reverse | 6.45 | 5.15 on dark, 5.48 on signal |
| Mint #8BE1D3 on ink or reverse, including focus and hover | 12.29 | 9.81 on dark |
| Rule #90A4B4 on ink, including controls | 7.26 | 5.79 on dark |
| Rust #A63514 on paper | 6.08 | 5.02 on paper |
| Stub ink #5C4500 on #FFF3BF | 8.16 | Opaque fill |

Conservative grid samples use #1F2832, #E1DFD9 and #E86036 respectively. All meaningful signals include words. The scan line, title contours and glowing dot convey no measurement.
