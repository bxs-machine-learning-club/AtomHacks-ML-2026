### AtomHacks ML Track: Self-Supervised Video Continuation Dataset

This folder contains a preprocessing script that converts the Kinetics-700 dataset on HuggingFace (specifically `mteb/kinetics-700-2020`) into a **multiple-choice video continuation** dataset centered on **animal-related videos**. The resulting dataset is designed to be easy for high school participants to use in the ML-themed track.

### 1. Final dataset format for participants

- **Root directory**: `ml_track_dataset/`
  - **`clips/`**: all video clips used in the task
    - `clips/train/context/*.mp4` – context clips
    - `clips/train/continuation/*.mp4` – candidate continuation clips
    - `clips/val/context/*.mp4` – (optional) validation context clips
    - `clips/val/continuation/*.mp4` – (optional) validation continuation clips
  - **`train.jsonl`**: training examples, one JSON per line
  - **`val.jsonl`**: validation examples, one JSON per line (if validation split exists)

Each JSON line in `train.jsonl` / `val.jsonl` looks like:

```json
{
  "id": "train_12345",
  "context": "clips/train/context/train_12345_ctx.mp4",
  "options": [
    "clips/train/continuation/train_67890_cont.mp4",
    "clips/train/continuation/train_12345_cont.mp4",
    "clips/train/continuation/train_54321_cont.mp4",
    "clips/train/continuation/train_99999_cont.mp4"
  ],
  "answer": 1
}
```

- **`context`**: relative path to the short context clip (what the participants see first).
- **`options`**: list of relative paths to candidate continuations.
- **`answer`**: index (0-based) into `options` of the **true continuation**, i.e., the clip that comes from the same original Kinetics video as the context.

You can share the entire `ml_track_dataset` directory (zipped) with participants. They do **not** see any original Kinetics class labels, only the self-supervised continuation signal.

### 2. How the preprocessing works

- **Source**: Kinetics-700 (or similar) from HuggingFace via `datasets.load_dataset`.
- **Filtering to animals**:
  - The script keeps only examples whose textual label contains any common animal-related keyword (e.g., `"cat"`, `"dog"`, `"horse"`, `"bird"`, `"fish"`, etc.).
- **Per-video processing**:
  - Download / materialize each selected video locally (via the HuggingFace dataset).
  - Split it into two contiguous clips using `moviepy`:
    - **Context clip**: first `--context-seconds` seconds (default 1.5s).
    - **Continuation clip**: immediately following `--continuation-seconds` seconds (default 1.5s).
  - Save them to:
    - `clips/<split>/context/<split>_<idx>_ctx.mp4`
    - `clips/<split>/continuation/<split>_<idx>_cont.mp4`
- **Multiple-choice construction**:
  - For each processed video:
    - Use its own continuation clip as the **correct** option.
    - Sample `num_choices - 1` *negative* continuations from **other videos with the same animal label** (so the task is non-trivial).
    - Shuffle the options and record the index of the correct continuation as `answer`.
  - Write one JSON object per example to `<split>.jsonl`.

This yields a clean self-supervised task: given a context clip, select the correct continuation from several plausible options.

### 3. Setup instructions (organizer machine)

1. **Create / use a Python environment** (Python 3.9+ recommended):
   - `python -m venv .venv`
   - `source .venv/bin/activate` (macOS / Linux) or `.venv\Scripts\activate` (Windows).
2. **Install dependencies**:
   - `pip install -r requirements.txt`
3. **Make sure `ffmpeg` is installed** on your system (needed by `moviepy`):
   - On macOS with Homebrew: `brew install ffmpeg`
   - On Ubuntu/Debian: `sudo apt-get install ffmpeg`

### 4. Running the preprocessing

From the project root (`/Users/ZMan/Desktop/ML_AtomHacks_2026` in your case), run:

```bash
python preprocess_kinetics_ssl.py \
  --dataset-name mteb/kinetics-700-2020 \
  --out-dir ml_track_dataset \
  --max-train-videos 1200 \
  --max-val-videos 400 \
  --num-choices 4 \
  --context-seconds 1.5 \
  --continuation-seconds 1.5
```

- **`--dataset-name`**:
  - Recommended is ``mteb/kinetics-700-2020`` (the public Kinetics-700 release on HuggingFace).
- **`--max-train-videos` / `--max-val-videos`**:
  - Control how many animal videos to process. You can scale these up or down depending on disk space and time.
- **`--num-choices`**:
  - Number of multiple-choice options per example (including the correct one).
- **`--context-seconds` / `--continuation-seconds`**:
  - Duration in seconds of the context and continuation clips.

The script will:

- Download the specified Kinetics dataset splits via HuggingFace.
- Filter to animal-related labels.
- Split videos into context/continuation clips.
- Build `train.jsonl` and `val.jsonl` with multiple-choice examples.

### 5. What participants see and do

- **Inputs they see**:
  - `ml_track_dataset/train.jsonl` and `ml_track_dataset/val.jsonl`
  - The `clips/` folder with all mp4 files.
- **Typical training flow**:
  - Load each JSON line.
  - Read and transform the context clip + each candidate continuation.
  - Train a model (e.g., CNN+RNN, 3D CNN, video transformer, or a simpler baseline) to predict the correct `answer` index.
  - Evaluate on the validation set (or a hidden test set you prepare similarly).

You can optionally create a **public test split** by re-running the script with a different `--out-dir` or by splitting `train.jsonl` further and **removing the `answer` field** from the public file while keeping an answer key privately.

### 6. Notes and practical tips

- **Runtime and storage**:
  - Kinetics-700 is large; the default `max_trai n_videos`/`max_val_videos` are intentionally modest for hackathon use.
  - You can experiment on a smaller subset first (e.g., `--max-train-videos 50`) to confirm everything runs smoothly.
- **License / attribution**:
  - Ensure you respect the Kinetics license terms and clearly attribute the dataset in your hackathon materials.
- **Sanity checks**:
  - Before releasing, manually open a few context and continuation clips and verify that:
    - Context and correct continuation are from the same underlying video and flow naturally.
    - Negative options look similar in theme (same animal label), making the task interesting.

This setup should give your AtomHacks ML track a well-scoped, engaging self-supervised learning challenge that’s approachable for high school students while still being rich enough for creative modeling approaches.

