# Modified by izmgamestudios (Teknodoz Verify), 2026. Changes from upstream ReStraV:
#   - Label alignment fix: features are paired with labels via the indices of
#     the videos that actually decoded. Upstream zipped all paths/labels with
#     the (shorter) feature batch, so one bad video shifted every later label
#     in that batch.
#   - No phantom rows: datasets grow as rows are written. Upstream pre-sized
#     them to len(all_videos), so failed videos left all-zero rows labelled 0
#     ("fake") with an empty path, which train.py then trained on.
#   - Failed videos are listed in failed_videos.txt; a batch where nothing
#     decodes no longer crashes the run.
#   - Paths resolve relative to this file (not the cwd); device and batch size
#     can be set with RESTRAV_DEVICE / RESTRAV_BATCH_SIZE (upstream: cuda:1, 128).
import os
import sys
from pathlib import Path

import h5py
import torch
from tqdm import tqdm

DATA_DIR = Path(__file__).resolve().parent
repo_root = DATA_DIR.parent
sys.path.insert(0, str(repo_root))

import dinov2_features as d2  # noqa: E402

batch_size = int(os.getenv("RESTRAV_BATCH_SIZE", "16"))
device = os.getenv("RESTRAV_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")

real_root = DATA_DIR / "TRAINING_DATA" / "REAL"
fake_root = DATA_DIR / "TRAINING_DATA" / "FAKE"
output_h5 = DATA_DIR / "training_features.h5"
failed_log = DATA_DIR / "failed_videos.txt"


def extract(all_videos, output_h5, batch_size, device, failed_log=None):
    """Write features for (path, label) pairs to output_h5. Returns (written, failed_paths)."""
    failed_paths = []
    written = 0

    with h5py.File(output_h5, "w") as h5f:
        dt = h5py.special_dtype(vlen=str)
        path_ds = h5f.create_dataset("path", (0,), maxshape=(None,), dtype=dt)
        label_ds = h5f.create_dataset("label", (0,), maxshape=(None,), dtype="i")
        feat_ds = h5f.create_dataset("features", (0, 21), maxshape=(None, 21), dtype="f")

        for idx in tqdm(range(0, len(all_videos), batch_size), desc="Extracting features"):
            batch_items = all_videos[idx:idx + batch_size]
            batch_paths = [p for p, _ in batch_items]
            batch_labels = [l for _, l in batch_items]

            Z, valid = d2.extract_dinov2_embeddings(batch_paths, device=device, return_indices=True)
            valid_set = set(valid)
            failed_paths.extend(p for i, p in enumerate(batch_paths) if i not in valid_set)
            if Z is None:
                continue

            feats = d2.features_from_Z(Z).cpu().numpy()
            assert len(feats) == len(valid), "feature/label count mismatch"

            n = len(valid)
            new_size = written + n
            for ds in (path_ds, label_ds, feat_ds):
                ds.resize(new_size, axis=0)
            path_ds[written:new_size] = [batch_paths[i] for i in valid]
            label_ds[written:new_size] = [batch_labels[i] for i in valid]
            feat_ds[written:new_size, :] = feats
            written = new_size

    if failed_log is not None:
        Path(failed_log).write_text("".join(f"{p}\n" for p in failed_paths), encoding="utf-8")
    return written, failed_paths


def main():
    real_videos = sorted(real_root.rglob("*.mp4"))
    fake_videos = sorted(fake_root.rglob("*.mp4"))
    all_videos = [(str(p), 1) for p in real_videos] + [(str(p), 0) for p in fake_videos]

    print(f"Found {len(real_videos)} real and {len(fake_videos)} fake videos.")
    print(f"device={device} batch_size={batch_size}")

    written, failed = extract(all_videos, output_h5, batch_size, device, failed_log)

    print(f"Saved features for {written} videos to {output_h5}")
    if failed:
        print(f"{len(failed)} videos could not be decoded; see {failed_log}")


if __name__ == "__main__":
    main()
