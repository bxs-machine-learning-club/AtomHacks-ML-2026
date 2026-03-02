import argparse
import json
import os
import random
from dataclasses import dataclass
from typing import List, Dict, Any

import numpy as np
from datasets import load_dataset
from moviepy import VideoFileClip
from tqdm import tqdm


ANIMAL_KEYWORDS = {
    "animal",
    "cat",
    "dog",
    "horse",
    "cow",
    "sheep",
    "goat",
    "pig",
    "chicken",
    "rooster",
    "duck",
    "goose",
    "bird",
    "parrot",
    "fish",
    "shark",
    "whale",
    "dolphin",
    "bear",
    "lion",
    "tiger",
    "leopard",
    "cheetah",
    "monkey",
    "ape",
    "gorilla",
    "panda",
    "rabbit",
    "hamster",
    "mouse",
    "rat",
    "snake",
    "lizard",
    "turtle",
    "frog",
    "insect",
    "spider",
}


@dataclass
class ExampleSpec:
    example_id: str
    context_path: str
    option_paths: List[str]
    answer_index: int


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def is_animal_label(label: str) -> bool:
    lower = label.lower()
    return any(word in lower for word in ANIMAL_KEYWORDS)


def split_video_into_clips(
    src_path: str,
    context_out: str,
    cont_out: str,
    context_seconds: float,
    continuation_seconds: float,
) -> bool:
    """
    Split a single video into two back-to-back clips.

    Returns True if succeeded, False on error.
    """
    try:
        with VideoFileClip(src_path) as clip:
            duration = float(clip.duration or 0.0)
            total_needed = context_seconds + continuation_seconds
            if duration <= total_needed + 0.1:
                return False

            # Simple contiguous split: [0, context), [context, context+cont)
            context_clip = clip.subclip(0, context_seconds)
            continuation_clip = clip.subclip(context_seconds, context_seconds + continuation_seconds)

            context_clip.write_videofile(
                context_out,
                codec="libx264",
                audio=False,
                verbose=False,
                logger=None,
            )
            continuation_clip.write_videofile(
                cont_out,
                codec="libx264",
                audio=False,
                verbose=False,
                logger=None,
            )
        return True
    except Exception:
        return False


def build_examples_for_split(
    hf_split,
    split_name: str,
    out_root: str,
    max_videos: int,
    num_choices: int,
    context_seconds: float,
    continuation_seconds: float,
    random_seed: int,
) -> None:
    rng = random.Random(random_seed)

    raw_video_dir = os.path.join(out_root, "raw_videos", split_name)
    context_dir = os.path.join(out_root, "clips", split_name, "context")
    cont_dir = os.path.join(out_root, "clips", split_name, "continuation")
    ensure_dir(raw_video_dir)
    ensure_dir(context_dir)
    ensure_dir(cont_dir)

    # Filter to animal-related labels
    indices = [i for i, ex in enumerate(hf_split) if is_animal_label(str(ex["label"]))]  # type: ignore[index]
    if max_videos is not None and max_videos > 0:
        indices = indices[:max_videos]

    print(f"{split_name}: using {len(indices)} animal-related videos")

    label_to_items: Dict[str, List[Dict[str, Any]]] = {}
    processed_items: List[Dict[str, Any]] = []

    for idx in tqdm(indices, desc=f"Downloading {split_name} videos"):
        ex = hf_split[idx]
        label = str(ex["label"])
        # Each example has a 'video' column with a file-like object
        video = ex["video"]
        # HuggingFace video feature exposes a path via ".path" when materialized to disk
        if hasattr(video, "path") and video.path is not None:
            src_path = video.path
        else:
            # Fallback: save buffer to a temp file
            src_path = os.path.join(raw_video_dir, f"{split_name}_{idx}.mp4")
            if not os.path.exists(src_path):
                with open(src_path, "wb") as f:
                    f.write(np.array(video["bytes"], dtype=np.uint8).tobytes())  # type: ignore[index]

        vid_id = f"{split_name}_{idx}"
        context_out = os.path.join(context_dir, f"{vid_id}_ctx.mp4")
        cont_out = os.path.join(cont_dir, f"{vid_id}_cont.mp4")

        ok = split_video_into_clips(
            src_path,
            context_out,
            cont_out,
            context_seconds=context_seconds,
            continuation_seconds=continuation_seconds,
        )
        if not ok:
            continue

        item = {
            "id": vid_id,
            "label": label,
            "context_path": os.path.relpath(context_out, out_root),
            "cont_path": os.path.relpath(cont_out, out_root),
        }
        processed_items.append(item)
        label_to_items.setdefault(label, []).append(item)

    # Build multiple-choice examples
    examples: List[ExampleSpec] = []
    for item in processed_items:
        label = item["label"]
        same_label_items = label_to_items.get(label, [])
        # Need at least num_choices-1 negatives + this item
        if len(same_label_items) < num_choices:
            continue

        negatives = [it for it in same_label_items if it["id"] != item["id"]]
        if len(negatives) < num_choices - 1:
            continue

        neg_samples = rng.sample(negatives, num_choices - 1)
        option_paths = [item["cont_path"]] + [neg["cont_path"] for neg in neg_samples]
        rng.shuffle(option_paths)
        answer_index = option_paths.index(item["cont_path"])

        examples.append(
            ExampleSpec(
                example_id=item["id"],
                context_path=item["context_path"],
                option_paths=option_paths,
                answer_index=answer_index,
            )
        )

    out_jsonl = os.path.join(out_root, f"{split_name}.jsonl")
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for ex in examples:
            rec = {
                "id": ex.example_id,
                "context": ex.context_path,
                "options": ex.option_paths,
                "answer": ex.answer_index,
            }
            f.write(json.dumps(rec) + "\n")

    print(f"Wrote {len(examples)} examples to {out_jsonl}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Preprocess Kinetics-700 into a self-supervised multiple-choice "
            "video continuation dataset focused on animals."
        )
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="kinetics700",
        help="HuggingFace dataset identifier for Kinetics-700 (adjust if needed).",
    )
    parser.add_argument(
        "--subset",
        type=str,
        default=None,
        help="Optional subset/config name if required by the dataset.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="ml_track_dataset",
        help="Output directory for processed clips and JSONL files.",
    )
    parser.add_argument(
        "--max-train-videos",
        type=int,
        default=200,
        help="Maximum number of animal videos to use from the training split.",
    )
    parser.add_argument(
        "--max-val-videos",
        type=int,
        default=80,
        help="Maximum number of animal videos to use from the validation split.",
    )
    parser.add_argument(
        "--num-choices",
        type=int,
        default=4,
        help="Number of answer options per example (including the correct continuation).",
    )
    parser.add_argument(
        "--context-seconds",
        type=float,
        default=1.5,
        help="Length (in seconds) of the context clip.",
    )
    parser.add_argument(
        "--continuation-seconds",
        type=float,
        default=1.5,
        help="Length (in seconds) of the continuation clip.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="Random seed for sampling negatives and shuffling options.",
    )

    args = parser.parse_args()

    ensure_dir(args.out_dir)

    print(f"Loading dataset '{args.dataset_name}'...")
    if args.subset:
        ds = load_dataset(args.dataset_name, args.subset)
    else:
        ds = load_dataset(args.dataset_name)

    # Kinetics-style datasets usually have 'train' and 'validation' splits
    train_split_name = "train" if "train" in ds else next(iter(ds.keys()))
    val_split_name = "validation" if "validation" in ds else None

    print(f"Using train split: {train_split_name}")
    if val_split_name:
        print(f"Using validation split: {val_split_name}")

    build_examples_for_split(
        hf_split=ds[train_split_name],
        split_name="train",
        out_root=args.out_dir,
        max_videos=args.max_train_videos,
        num_choices=args.num_choices,
        context_seconds=args.context_seconds,
        continuation_seconds=args.continuation_seconds,
        random_seed=args.seed,
    )

    if val_split_name:
        build_examples_for_split(
            hf_split=ds[val_split_name],
            split_name="val",
            out_root=args.out_dir,
            max_videos=args.max_val_videos,
            num_choices=args.num_choices,
            context_seconds=args.context_seconds,
            continuation_seconds=args.continuation_seconds,
            random_seed=args.seed + 1,
        )

    print("Done. You can now package the 'ml_track_dataset' directory for participants.")


if __name__ == "__main__":
    main()

