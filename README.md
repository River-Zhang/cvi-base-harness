<h1 align="center">Code-Native Visual Intelligence</h1>

<p align="center">
  <strong>Operationalizing Visual Knowledge through Executable Programs</strong><br>
  Zechuan Zhang · Anmin Liu · Xinyu Zheng · Zongxin Yang · Yi Yang<br>
  Zhejiang University
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.14575"><img alt="arXiv paper 2612.14575" src="assets/badges/arxiv.svg" width="131" height="36"></a>
  <a href="https://huggingface.co/datasets/RiverZ/CVI-Bench"><img alt="CVI-Bench on Hugging Face" src="assets/badges/hugging-face.svg" width="151" height="36"></a>
  <a href="https://river-zhang.github.io/code-native-visual-intelligence/"><img alt="CVI project page" src="assets/badges/project.svg" width="144" height="36"></a>
  <a href="docs/protocol.md"><img alt="CVI scoring protocol" src="assets/badges/protocol.svg" width="157" height="36"></a>
</p>

Can a multimodal language model write a program that draws a correct visual prediction? In the base harness, the model receives a task prompt and its input images. It returns Python code that uses NumPy and four drawing primitives. A fixed renderer executes the strokes and the evaluator scores the resulting pixels or flow field.

[![Figure 2. Three examples trace visual evidence through a drawing program to a segmentation mask, optical flow field and depth map.](assets/figure-2.png)](assets/figure-2.png)

## 1. Replay a drawing locally

<img src="assets/generation-030.gif" align="right" width="142" alt="Brush strokes draw ten triangles and five squares.">

Replay GPT-6 Astra’s archived program for “Ten triangles and five squares on a black background.” It draws 3,179 strokes on a 1024 × 1024 canvas. This example runs on CPU with Python 3.10+ (install `python3-venv` on Ubuntu) and uses no API credits.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python replay_example.py
```

Open `outputs/generation_030/prediction.png`. The script compares its rendered RGB values against the archived prediction.

<br clear="all">

## 2. Run your own model

Start in the repository root with the environment from §1 active. For model-generated programs, use a Linux host with bubblewrap and unprivileged user namespaces. On Ubuntu 22.04, install the isolated worker’s system Python packages with `sudo apt-get install bubblewrap python3-numpy python3-pil`. The worker uses Pillow 9.0.1. Install the Hugging Face CLI in the controller environment:

```sh
python -m pip install huggingface_hub
export DATA=data/cvi_bench
export REV=1fba0efc34965e3399f2be5c7e64d205bfa31519
export MODEL=my-vlm
export CVI_MODEL_URL=http://localhost:8000/v1/chat/completions
```

Replace `MODEL` and `CVI_MODEL_URL` with the model ID and full chat-completions URL served by your multimodal endpoint. Set `CVI_API_KEY` in your environment if the endpoint requires authentication. For an in-process model or a native SDK, add `--adapter my_adapter:generate` to the same run commands. The function receives the task prompt and ordered input images and returns Python source. [Adapter contract and example](docs/run.md#connect-a-model)

### One case

This example asks the model to draw the mask for **“a small giraffe.”** Its input and reference mask are included in the public dataset. A single-case run uses seed 0.

```sh
hf download RiverZ/CVI-Bench --repo-type dataset --revision "$REV" \
  --local-dir "$DATA" --include 'cases.jsonl' --include 'tasks/referring/referring_10160/*'
python -m cvi.run --dataset "$DATA" --model "$MODEL" \
  --case referring_10160 --out outputs/my-model
```

Open `outputs/my-model/seed_0/referring/referring_10160/`. Inspect `program.py`, `strokes.json`, `prediction.png` and the IoU in `result.json`. The runner independently replays the strokes before scoring.

### The complete benchmark

CVI-Bench covers four segmentation tasks, optical flow, depth, surface normals, image editing and text-to-image generation. Of the 420 cases, 280 ship ready to run. For the other 140, obtain the source files for ReasonSeg, GIE-Bench, NYUv2 and MPI Sintel using the [pinned download guide](https://huggingface.co/datasets/RiverZ/CVI-Bench/blob/1fba0efc34965e3399f2be5c7e64d205bfa31519/SOURCES.md). Place them under `sources/` in the structure shown there.

```sh
hf download RiverZ/CVI-Bench --repo-type dataset --revision "$REV" \
  --local-dir "$DATA" --exclude 'results/*'
python -m pip install -r "$DATA/tools/requirements.txt"
python "$DATA/tools/restore.py" --sources sources --all
python -m cvi.run --dataset "$DATA" --model "$MODEL" \
  --all --out outputs/my-model --defer-judges
```

This runs 420 cases at seeds 0, 1 and 2 (**1,260 model runs**). The harness reuses completed work in the same output directory. Seven tasks are scored locally. Editing and generation retain their drawings for judging. To obtain all nine scores and the overall Visual Production Score (VPS), configure the [editing and generation judges](docs/run.md#score-editing-and-generation), then run:

```sh
python -m cvi.run --dataset "$DATA" --model "$MODEL" --all --out outputs/my-model
```

See `outputs/my-model/summary.json` for completion counts and scores. Append `--plan` to inspect the selection without calling a model. New models default to 100,000 strokes. Archived model IDs use the [per-case settings](configs/base-settings.csv). For endpoints with smaller token limits or a different reasoning interface, see [model options](docs/run.md#connect-a-model).

## 3. Reproduce the paper’s base-model leaderboard

With the dataset restored as in §2, fetch the archived score index, model list and surface-normal predictions. The leaderboard recomputes the normal threshold statistic from the RGB predictions and derives the zero-motion baseline from the restored flow targets.

```sh
hf download RiverZ/CVI-Bench --repo-type dataset --revision "$REV" \
  --local-dir "$DATA" --include 'models.json' --include 'results.jsonl' --include 'results/*/seed_*/normals/*.png'
python -m cvi.leaderboard "$DATA" > scores.csv
```

The CSV contains nine task metrics, VPS and average task rank for each of the 12 base models. Reference values are **67.87 VPS for GPT-6.2 Astra** and **2.22 mean task rank for GPT-6 Astra**. [Metric definitions and aggregation](docs/protocol.md)

## License and citation

The original software is available under the [MIT License](LICENSE). The [dataset source terms](https://huggingface.co/datasets/RiverZ/CVI-Bench/blob/1fba0efc34965e3399f2be5c7e64d205bfa31519/ATTRIBUTION.md) and [evaluator license](harness/judges/LICENSE-Apache-2.0) apply to their respective materials.

```bibtex
@misc{zhang2026cvi,
  title = {Code-Native Visual Intelligence},
  author = {Zhang, Zechuan and Liu, Anmin and Zheng, Xinyu and Yang, Zongxin and Yang, Yi},
  year = {2026},
  eprint = {2612.14575},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.14575}
}
```
