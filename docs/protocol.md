# Base experiment

## Model input and budget

Use a fresh context for each model, case and repetition. Give the model the drawing instructions, case prompt, and the images listed for the task. Its response is a complete Python program. Record the provider model ID, request configuration, raw program, stroke count, rendered output, replay check and final score. Keep reference masks, targets, judging rubrics and scores on the evaluation side.

The released case metadata contains a shared task prompt. Provider-specific requests can differ in message layout. Reference instructions are available for [perception](perception-instructions.txt), [creation](creation-instructions.txt) and [flow](../harness/flow/COMMON_PROMPT.txt). For flow, the runner builds the request for the selected API style. The two frames must stay in temporal order.

The [configuration CSV](../configs/base-settings.csv) records base settings for 12 models × 420 cases. Static-task settings come from the archived run plans. Flow uses the frozen high-effort, 128,000-output-token, 100,000-stroke protocol. The CSV describes planned settings. The dataset indexes the final scored predictions. A seed label (0, 1 or 2) identifies a separate repetition. Provider sampling can vary on a new run.

Use the width and height in each released case. For example, all 50 text-to-image cases in the pinned release specify a 1024 × 1024 canvas. Editing starts on the source RGB image. Generation starts on black. The program can compute with NumPy and access the supplied pixels. Visible marks use the canvas API. Polygon and ellipse fills expand into scanline strokes, which count toward the budget. The evaluator replays the stroke list and checks the pixels before scoring.

## Tasks and scores

| Task | Cases | Primary score | Contribution to VPS |
|---|---:|---|---|
| Semantic segmentation | 50 | Pool class intersections and unions, then average IoU over classes with positive union, including background | Pooled mIoU |
| Instance segmentation | 50 | Mean per-image, class-agnostic F1 at IoU ≥ 0.5 | F1 |
| Referring segmentation | 50 | Sum foreground intersections and unions across images, then divide | Cumulative IoU |
| Reasoning segmentation | 50 | Mean image IoU | Mean IoU |
| Optical flow | 20 | EPE on valid pixels, averaged over images | max(0, 1 − round EPE / zero-motion EPE) |
| Image editing | 50 | UGE on a 1–5 scale | (UGE − 1) / 4 |
| Depth | 50 | Mean image AbsRel after affine alignment in inverse depth | Fraction within a factor of 1.25, averaged over images |
| Surface normals | 50 | Mean angular error in degrees | Fraction below 11.25°, averaged over images |
| Text-to-image generation | 50 | VQAScore | VQAScore |

Compute the nine task scores separately in each repetition. VPS is 100 times the mean of the 27 normalized values. The flow normalization uses the same 20-pair zero-motion reference (10.742635 pixels) for every model. The dataset marks the missing Kimi result and records the 19 complete three-run pairs used for its flow aggregate. Average rank uses the unrounded native metric for each task, ranks models in the appropriate direction and averages the nine ranks; tied values share their average rank.
