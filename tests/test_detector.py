import pytest

from verify import detector
from verify.detector import ModelUnavailable, decide


@pytest.mark.parametrize(
    "prob, tau, label",
    [
        (0.95, 0.5, "REAL"),
        (0.05, 0.5, "AI"),
        (0.55, 0.5, "UNCERTAIN"),
        (0.45, 0.5, "UNCERTAIN"),
        (0.70, 0.75, "UNCERTAIN"),
        (0.60, 0.75, "AI"),
    ],
)
def test_decide_labels(prob, tau, label):
    assert decide(prob, tau).label == label


def test_decide_clamps_and_scores():
    v = decide(1.7, 0.5)
    assert v.prob_real == 1.0
    assert v.authenticity_score == 100
    assert decide(0.123, 0.5).authenticity_score == 12


def test_missing_weights_raise_user_facing_error(tmp_path, monkeypatch):
    monkeypatch.setenv("TEKNODOZ_WEIGHTS_DIR", str(tmp_path))
    monkeypatch.delenv("TEKNODOZ_MODEL_REPO", raising=False)
    with pytest.raises(ModelUnavailable):
        detector._weights_dir()


def test_local_weights_dir_is_used(tmp_path, monkeypatch):
    for name in detector.REQUIRED_WEIGHT_FILES:
        (tmp_path / name).write_bytes(b"x")
    monkeypatch.setenv("TEKNODOZ_WEIGHTS_DIR", str(tmp_path))
    assert detector._weights_dir() == tmp_path
