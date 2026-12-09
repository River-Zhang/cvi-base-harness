# Run one optical flow case

The example uses the Clean render of Sintel alley_1 at frame 0041. The model sees two 512 × 218 frames and predicts displacement from the first to the second. The numeric output has shape (218, 512, 2). Its components are horizontal and vertical displacement in input-grid pixels.

Use the dataset checkout from the main README. To download only this example, use the same pinned revision with the following file selection.

```sh
hf download RiverZ/CVI-Bench --repo-type dataset \
  --revision 1fba0efc34965e3399f2be5c7e64d205bfa31519 --local-dir data/cvi_bench \
  --include 'SOURCES.md' --include 'upstream_cases.jsonl' --include 'tools/*' --include 'cases.jsonl' --include 'tasks/flow/sintel_alley_1_frame_0041_clean/*' \
  --include 'results/gpt-6-astra/seed_0/flow/sintel_alley_1_frame_0041_clean.npy'
```

Obtain the MPI Sintel training files listed in the downloaded `data/cvi_bench/SOURCES.md` and place them under `sources/Sintel/`. Restore the two input frames, flow and validity mask before running the example.

```sh
python -m pip install -r data/cvi_bench/tools/requirements.txt
python data/cvi_bench/tools/restore.py --sources sources --case sintel_alley_1_frame_0041_clean
```

## Prepare the request

```sh
DATA=data/cvi_bench
CASE=sintel_alley_1_frame_0041_clean
RUN=outputs/flow-alley-0041
python -m cvi.case "$DATA" "$CASE" --model gpt-6-astra --out outputs/flow-input
python harness/flow/run.py prepare --sample outputs/flow-input/sample.json \
  --config configs/flow-astra.json --out "$RUN"
```

Preparation writes the request and a manifest of input and runtime hashes. Each run directory holds one attempt. Choose a fresh run directory for another repetition.

## Execute a program and score it

The archived flow executor requires Linux with bubblewrap, and system Python 3 with NumPy and Pillow 9.0.1 available to `/usr/bin/python3`. On the verified environment we used `/usr/bin/python3` for both commands below. The worker runs in an isolated process with a 55-second CPU budget, a 70-second wall limit and access to the two input images.

```sh
cp examples/flow_alley_0041.py "$RUN/program.py"
/usr/bin/python3 harness/flow/run.py execute --out "$RUN"
/usr/bin/python3 harness/flow/run.py score --out "$RUN" \
  --gt "$DATA/tasks/flow/$CASE/target.npy" --valid "$DATA/tasks/flow/$CASE/valid.npy"
```

Execution writes the stroke list, RGB rendering and decoded `execution/flow.npy`. The archived GPT-6 Astra program should reproduce **0.23434906 pixels EPE**. The compact scorer also accepts a new prediction already expressed as a numeric flow array.

```sh
python -m cvi.flow "$DATA/tasks/flow/$CASE" "$RUN/execution/flow.npy"
```

## Run your model on these frames

Use the same entry point and endpoint settings as in section 2 of the main README.

```sh
python -m cvi.run --dataset data/cvi_bench --model "$MODEL" \
  --case sintel_alley_1_frame_0041_clean --out outputs/my-model
```
