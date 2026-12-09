# Running CVI-Bench

## Install the drawing worker

The runner and the drawing worker use separate Python environments. On Ubuntu 22.04 install the worker packages with `sudo apt-get install bubblewrap python3-numpy python3-pil python3-venv`. Follow section 1 of the README to install the runner. The isolated worker uses `/usr/bin/python3` with Pillow 9.0.1. The runner verifies the worker can start before the first model request. Hosts must permit unprivileged user namespaces.

## Connect a model

The two built-in transports take a **complete endpoint URL** in `CVI_MODEL_URL` and an optional bearer credential in `CVI_API_KEY`. The default `--api chat` sends chat completions with a system message, ordered PNGs, `max_tokens` and `reasoning_effort`. Use `--api responses` with a Responses endpoint for streamed responses, `max_output_tokens` and `reasoning.effort`.

A Python adapter works for an in-process model or a provider with its own SDK. Put an importable module on the Python path and pass `--adapter module:function`. The function receives one dictionary and returns the model’s final program text, optionally fenced as Python. See the [working interface example for Claude](../examples/anthropic_adapter.py). To use that example, install `anthropic` in the runner environment, set `ANTHROPIC_API_KEY` and set `MODEL` to your provider’s model ID.

```sh
python -m cvi.run --dataset data/cvi_bench --model "$MODEL" \
  --adapter examples.anthropic_adapter:generate --case referring_10160 --out outputs/claude
```

| Request field | Value available to the adapter |
|---|---|
| `instructions`, `prompt` | Brush API and task-specific instruction, ready to pass to the model |
| `images` | Ordered list of PNG **bytes**. Generation gets none, flow gets two consecutive frames, the other tasks get one image. |
| `model`, `task`, `case_id`, `seed` | Model ID, task and run identity. A seed labels an independent repetition. |
| `size`, `max_strokes`, `max_output_tokens`, `reasoning_effort` | Canvas dimensions in pixels `[width, height]` and the configured budgets |

The adapter starts a fresh context for each request. The runner supplies the task’s public inputs. Evaluation targets stay with the scorer. Known model IDs use the released per-case settings. New model IDs default to high reasoning effort, 100,000 strokes and 24,576 output tokens, or 128,000 tokens for flow. For endpoints with a smaller limit use `--max-output-tokens N`. Use `--reasoning-effort omit` for a model without an effort setting. Record overrides when comparing with the paper.

## Select cases and resume

Read `cases.jsonl` in the pinned dataset for task names and case IDs. The `asset_access` field identifies 280 bundled cases and 140 cases that need upstream inputs and references. Restore the latter with the [dataset guide](https://huggingface.co/datasets/RiverZ/CVI-Bench/blob/1fba0efc34965e3399f2be5c7e64d205bfa31519/SOURCES.md). For ReasonSeg and GIE-Bench, read the recovered instruction from the local case metadata. The counts are 50 each for semantic, instance, referring and reasoning segmentation, depth, normals, editing and generation, plus 20 optical-flow frame pairs. Select `--case CASE_ID` for one case (seed 0) or `--all` for all 420 cases (seeds 0, 1 and 2). Use `--all --seeds 0` for one pass. `--plan` reads only the index.

Each `--out` directory belongs to one model and configuration. Each case directory stores its request settings, model reply, code, stroke log, PNG, replay check and result. Flow also stores `flow.npy` in input-grid pixels. Rerunning with the same output directory reuses completed work. A request whose response was lost is recorded before the runner exits. After inspecting that case, `--retry-unanswered` permits a new call. The runner reports failures and pending judges separately. Overall VPS requires all nine tasks in all three repetitions.

## Score editing and generation

Editing uses the paper’s Terra UGE judge. Set `CVI_JUDGE_URL` to a Responses endpoint serving `gpt-6.1-terra` and `CVI_JUDGE_KEY` to its credential if required. Scoring sends the source and edited images in order, with the [paper’s UGE prompt](editing-judge.txt). Each new edit requires a separate judge request. The saved response contains the 1–5 rating.

Generation uses the GPU-based CLIP-FlanT5-XXL VQAScore evaluator. Use an environment with compatible CUDA PyTorch and torchvision. Install the evaluator into that environment with the following commands from the repo root. This exports the CLIP implementation at t2v_metrics revision `495706caa27fac440796e73c12439a35c47fceef`, which was used for the archived scores.

```sh
python -m pip install -r requirements.txt
python -m pip install 'transformers==4.40.2' 'tokenizers==0.19.1' \
  'huggingface-hub<1' sentencepiece accelerate protobuf tqdm
git clone https://github.com/linzhiqiu/t2v_metrics.git data/t2v_metrics
python harness/judges/prepare_clip_flant5.py \
  --dependency_repo data/t2v_metrics --out_dir data/clip-flant5-code
export PYTHONPATH="$PWD/data/clip-flant5-code${PYTHONPATH:+:$PYTHONPATH}"
```

Set `CVI_VQA_CACHE` for a specific weights cache and `CVI_VQA_DEVICE` for a specific GPU. The first use loads the `zhiqiulin/clip-flant5-xxl` weights and its vision encoder. To collect drawings before installing either judge, run with `--defer-judges`. Later, run the original command in the configured environment against the same output directory. Generation scoring reads each saved image and its original text prompt.
