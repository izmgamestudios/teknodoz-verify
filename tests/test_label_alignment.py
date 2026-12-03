"""Regression tests for the ReStraV label-misalignment bug.

Upstream silently dropped videos that failed to decode, so features shifted
against their labels, and failed videos left all-zero "fake" rows in the HDF5.
These tests use real (ffmpeg-generated) videos and a deterministic stand-in for
DINOv2, so they need torch/torchcodec/h5py/ffmpeg but no network or GPU.
"""

import importlib
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchcodec")
h5py = pytest.importorskip("h5py")
np = pytest.importorskip("numpy")
if shutil.which("ffmpeg") is None:
    pytest.skip("ffmpeg not installed", allow_module_level=True)

RESTRAV = Path(__file__).resolve().parent.parent / "restrav"


class FakeDinov2(torch.nn.Module):
    """Deterministic, input-dependent stand-in for DINOv2's forward_features."""

    def forward_features(self, x):
        pooled = torch.nn.functional.avg_pool2d(x, 56)  # [B, 3, 4, 4]
        return {
            "x_norm_clstoken": x.mean(dim=(2, 3)),  # [B, 3]
            "x_norm_patchtokens": pooled.flatten(2).transpose(1, 2),  # [B, 16, 3]
        }


@pytest.fixture(scope="module")
def modules():
    mp = pytest.MonkeyPatch()
    mp.setattr(torch.hub, "load", lambda *a, **k: FakeDinov2())
    mp.syspath_prepend(str(RESTRAV))
    mp.syspath_prepend(str(RESTRAV / "DATA"))
    for name in ("dinov2_features", "extract_training_features"):
        sys.modules.pop(name, None)
    d2 = importlib.import_module("dinov2_features")
    etf = importlib.import_module("extract_training_features")
    yield d2, etf
    mp.undo()
    for name in ("dinov2_features", "extract_training_features"):
        sys.modules.pop(name, None)


def _make_video(path: Path, hue: int) -> str:
    subprocess.run(
        [
            "ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi",
            "-i", f"testsrc2=size=160x120:rate=24:duration=3,hue=h={hue}",
            "-pix_fmt", "yuv420p", "-c:v", "libx264", str(path),
        ],
        check=True,
    )
    return str(path)


@pytest.fixture(scope="module")
def videos(tmp_path_factory):
    root = tmp_path_factory.mktemp("videos")
    real_a = _make_video(root / "real_a.mp4", 0)
    real_b = _make_video(root / "real_b.mp4", 60)
    fake_a = _make_video(root / "fake_a.mp4", 120)
    fake_b = _make_video(root / "fake_b.mp4", 240)
    broken = root / "broken.mp4"
    broken.write_bytes(b"not a video" * 100)
    # The broken file sits in the middle: upstream shifted every later row by one.
    return [(real_a, 1), (real_b, 1), (str(broken), 1), (fake_a, 0), (fake_b, 0)]


def _single_features(d2, path):
    return d2.features_from_Z(d2.extract_dinov2_embeddings([path])).numpy()[0]


def test_return_indices_skips_only_the_broken_video(modules, videos):
    d2, _ = modules
    paths = [p for p, _ in videos]
    z, valid = d2.extract_dinov2_embeddings(paths, return_indices=True)
    assert valid == [0, 1, 3, 4]
    assert z.shape[0] == 4


def test_default_mode_raises_instead_of_misaligning(modules, videos):
    d2, _ = modules
    with pytest.raises(ValueError, match="could not be decoded"):
        d2.extract_dinov2_embeddings([p for p, _ in videos])


def test_all_broken_batch_returns_none(modules, videos):
    d2, _ = modules
    z, valid = d2.extract_dinov2_embeddings([videos[2][0]], return_indices=True)
    assert z is None and valid == []


@pytest.mark.parametrize("batch_size", [1, 2, 5])
def test_hdf5_rows_match_their_own_path_and_label(modules, videos, tmp_path, batch_size):
    d2, etf = modules
    out = tmp_path / "features.h5"
    log = tmp_path / "failed.txt"

    written, failed = etf.extract(videos, out, batch_size, "cpu", log)

    assert written == 4
    assert failed == [videos[2][0]]
    assert log.read_text().strip() == videos[2][0]

    expected_label = {p: l for p, l in videos}
    with h5py.File(out, "r") as f:
        paths = [p.decode() if isinstance(p, bytes) else p for p in f["path"][:]]
        labels = f["label"][:]
        feats = f["features"][:]

    assert len(paths) == len(labels) == len(feats) == 4  # no phantom rows
    assert videos[2][0] not in paths
    for path, label, row in zip(paths, labels, feats):
        assert label == expected_label[path]
        np.testing.assert_allclose(row, _single_features(d2, path), rtol=1e-5, atol=1e-5)
        assert np.any(row != 0)
