# User flows

## Landing to demo

1. The page opens with the project title and summary over an optical illustration. The next section pairs the problem statement with a sourced OCT example. The skip link moves to main content.
2. **See the method** jumps to the method heading. The ordered diagram and caption describe retrieval, prediction and abstention. Navigation links also jump to Limitations and Team.
3. **Play film** opens the interactive presentation. **Open the demo** opens /#single. The three links directly below the hero open /#single, /#triage and /#bench. The results section also links to /#bench. App navigation links back to /landing.html.
4. The AI-usage link opens the local disclosure in context. Credits and licence stay visible.

## Single case

1. Connect to the local service. The example strip loads independently of the selected result. The stub flag, if known, stays visible throughout.
2. Select a sample or choose an image file. Keep focus on that control, mark the selected sample, set the results region busy and identify the loading state. Once ready, update the verdict, image, class scores and evidence together.
3. Read the verdict and its explanation, compare probabilities and inspect true neighbour labels. A selected disagreement example shows marked differences plus a tally.
4. Activate a neighbour tile. Inspect the enlarged example, class, index and distance in a modal. Close with the button or Escape and return to the same tile.
5. Choose another input. Supersede any earlier in-flight prediction. If there are no API samples, leave Upload image available.

## Triage

1. Open #triage. Fetch once when possible. Present the idle controls, queue rule and two empty lanes with Ready state.
2. Start plays the same test stream through both lanes every 300 ms. The urgent-position and oldest-ID/age figures update visually. Screen readers hear meaningful events in words.
3. Pause freezes the current frame. Resume continues at the next step. Leaving the tab pauses an active run. Re-entry offers Resume when there is progress.
4. Watch an ageing event and find the row marked Promoted with a priority weight. The trace remains visible until the next event or Reset.
5. At the last step the primary action becomes Replay. Replay starts at the first step. Reset returns to the ready state. Empty stream disables Start and Reset.

## Benchmark

1. Open #bench. Show macro-F1 by default. When valid results are available, scan the printed means, spread and within-dataset ranks.
2. Select accuracy, AUC, macro-F1 or balanced accuracy. Keep focus on the select. Update headings, chart interpretation and ranks together. Clear the earlier matrix.
3. Open a populated cell’s confusion matrix. Focus its title and keep the selected-cell treatment. The matrix includes model/dataset, axes, printed counts, recorded seed and an interpretation.
4. Close the matrix to restore the originating cell. If its data is missing, close the inline message the same way. If no eligible benchmark rows exist, the grid is replaced by “No results yet”.

## Recovery

| Event | User sees | Recovery |
|---|---|---|
| App is opened from disk or API unreachable | Local server unreachable with the command | Start the local service from Backend, open the served app and retry |
| Thumbnail request fails while API is reachable | Inline source error with Retry | Retry samples or upload an image |
| Unreadable upload or 400 | Specific image error | Choose another image |
| Upload >5 MB or 413 | File size error | Choose a smaller image |
| Network error during prediction | Failure message at the case region | Retry the selected input; continue using other controls |
| Triage stream unavailable | Inline service error | Retry; do not run a fabricated fallback |
| Empty triage stream | Two labelled empty lanes | Await a saved stream; run controls remain disabled |
| Metrics missing or filtered rows empty | No results yet | Keep view stable while waiting for saved runs |
| Invalid metrics or network error | Benchmark unavailable | Retry or correct invalid results input |
| Confusion matrix 404 | Matrix unavailable for this model/dataset | Select another cell or close the panel |

Tab semantics: Left/Right wrap through the strip, Home/End go to first/last and Enter or Space activates. Tab moves into the selected panel. Browser history and deep links restore selection in the served application.

## Presentation and recovery

The player opens on a settled cover. Play starts the title animation. Pause retains the exact frame. A paused chapter jump opens a readable still. An active jump replays that entrance. Notes pauses playback and shows the cue for that chapter. Escape dismisses the dialog. The end holds until Replay.

Try an image opens the saved strip, local image picker and JSON picker. A valid choice retells the case from Input. A pixel preview changes the class plot to counts and removes the verdict. Ties are explicit. A rejected file shows an error in the panel and leaves the last valid selection intact. When served on loopback, the user may send the chosen scan to the existing local prediction endpoint. An unsuccessful request retains the preview.

Results opens a CSV picker, followed by dataset and model group. View report jumps to chapter eight. Clear results returns to the pending report. Notes can export the current complete case and runs to a new offline copy. Do not distribute private images. No background saving occurs.
