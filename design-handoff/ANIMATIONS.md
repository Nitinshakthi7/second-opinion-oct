# Motion specification

[Watch the motion preview](assets/motion-preview.mp4). The recording shows the actual prototypes with motion enabled. Reload the landing preview to replay its entrance, or press Start in Triage to see sustained motion.

The landing hero uses layered depth and one-time reveals. The prototype screens use brief feedback at the point of interaction. Triage is the only sustained movement on the four detailed pages.

| Trigger | Motion | Timing | Reduced-motion equivalent |
|---|---|---|---|
| Landing opens | The backdrop settles from scale 1.018 to 1 and opacity .8 to 1. The independent title rises 7 px from .7 opacity. | Backdrop 240 ms and title 220 ms, both ease-out | Display the final static composition |
| Focus or hover on a demo destination | Move the adjacent arrow 4 px while the destination stays in position. | 180 ms ease-out | Immediate surface feedback |
| Reach a landing section | Heading and present content rise 7 px once when the section enters view. Content starts visible and remains usable without the observer. | 220 ms ease-out at 14% intersection | Section stays visible with no offset |
| Hover or keyboard-focus the primary hero CTA | The arrow moves 3 px towards its destination. Button surface feedback remains visible. | 180 ms ease-out | Immediate change of surface styling |
| Enter an app screen | Screen heading rises 7 px. The contextual diagram settles 7 px horizontally from .55 opacity. Controls and results keep their positions. | Header 220 ms, diagram 230 ms ease-out | Immediate |
| Select a single case | Probability bars scale from their left edge to their fixed values. Labels and exact percentages render immediately. | 220 ms ease-out | Bars appear at their final lengths |
| Open the neighbour dialog | Native dialog modal and focus appear immediately. The dialog surface eases into place. Closing restores focus to the same neighbour tile. | 220 ms entrance, immediate close | Immediate open and close |
| Open a confusion matrix | Matrix panel rises 7 px while the cell selection and panel focus update immediately. Counts and ranks remain stationary once shown. | 200 ms ease-out | Panel and focus appear immediately |
| Hover or press a control | Transition the background and border. Apply selected attributes, focus and disabled treatment immediately. | 180 ms ease-out | Immediate |
| Start, pause, resume, replay or reset | Update the primary button and state without moving keyboard focus unnecessarily. | Immediate | Same |
| Triage case arrives | Nudge the incoming row from 4 px below its settled position. Promotion and weight text update at once. | 180 ms ease-out per arriving row | Render the final positions immediately |
| Focus or an in-page link moves the viewport | Use ordinary document scrolling. | Browser default, no animated scroll | Same |

Use CSS transforms and opacity for entrances. Register each chapter once with IntersectionObserver. The source-frame rings may trace for 240 ms on initial render. The real scan remains stationary. With JavaScript disabled, chapter content is visible. Reduced motion disables all transforms, keyframes and transitions for these effects. Capture the selected fixture only after layout settles.

Keep replay data at 300 ms per step under either motion preference. Pause it on leaving the tab. Stop playback on completion. Continue to announce meaningful events and control transitions politely. Keep the last ageing event until a subsequent event or Reset.

## Presenter-controlled film

[Play the interactive timeline](prototypes/presentation.html) or [watch the silent film](assets/second-opinion-film.mp4). Presentation playback is opt-in. The longer timing below only applies in this mode. A single clock drives SVG paths, grouping, camera scale and typography. Each chapter starts with a 780 ms cubic ease-out mask and a 48 px rise, staggered per line. The camera settles over 800 ms, then moves in by at most 2.2%. A 340 ms wipe leads to the next chapter. Pause freezes the clock. Hold stops 450 ms before a boundary to keep the answer unobscured.

| Interval | Visual action | Presenter cue |
|---|---|---|
| 00–07 | 47 optical contours trace in sequence. The outlined word fills and the dot follows one changing curve. | When should the system hold back? |
| 07–15 | One input enlarges and a colour line sweeps across it in 2.12 s. | Point out what 28 × 28 loses. The line is decorative. |
| 15–23 | Four bars expand for 1.23 s each, staggered by 210 ms. | Compare the highest score with the runner-up. |
| 23–32 | Five paths branch and plates separate at 240 ms intervals. | Count matching labels before revealing the decision. |
| 32–39 | Full orange field. Two lines resolve 260 ms apart. The reason follows. | Read the exact reason. |
| 39–47 | Paper background with a 2 s line drawing that forks into two outputs. | Explain why agreement is dependent. |
| 47–56 | Cases move between saved steps 16 and 17 over 1.04 s. | Case 2 moves from sixth to fourth after waiting 15 steps. |
| 56–65 | The report builds row by row or reveals the planned evaluation protocol. | Explain how seeds are aggregated. |
| 65–72 | Three statements resolve over a final traced contour. | Take questions or choose another scan. |

With reduced motion, present the settled composition of each chapter. Play changes chapters at the same times with hard cuts. No interpolated sweep, camera motion or wipe. Use the HTML for this preference. The MP4 has fixed motion.
