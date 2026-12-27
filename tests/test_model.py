import pytest
import torch

from chessmind import ABLATIONS, ChessMindNet, ModelConfig, make_config
from chessmind.encode import collate, encode_board
from tests.conftest import random_boards


@pytest.fixture(scope="module")
def inputs():
    return collate([encode_board(b) for b in random_boards(24, seed=2)], "cpu")


@torch.no_grad()
def test_training_and_inference_paths_agree(tiny, inputs):
    """Training sorts squares by type to batch the typed FFNs; inference uses fixed-capacity groups."""
    tiny.eval()
    tiny.sorted_path = True
    a = tiny(**inputs)
    tiny.sorted_path = False
    b = tiny(**inputs)
    for k in ("policy_logits", "wdl_logits"):
        assert torch.allclose(a[k], b[k], atol=2e-5)


@torch.no_grad()
def test_batch_independence(tiny, inputs):
    """A position's output does not depend on what else is in the batch."""
    tiny.eval()
    full = tiny(**inputs)["policy_logits"][:5]
    assert torch.allclose(full, tiny(**{k: v[:5] for k, v in inputs.items()})["policy_logits"], atol=2e-5)


@pytest.mark.parametrize("ablation", sorted(ABLATIONS))
def test_ablations_run(ablation, inputs):
    m = ChessMindNet(make_config("tiny", ablation)).eval()
    with torch.no_grad():
        out = m(**inputs)
    assert out["policy_logits"].shape == (24, 1858) and out["wdl_logits"].shape == (24, 3)
    assert out["policy_logits"].isfinite().all()


def test_config_round_trip():
    cfg = make_config("base", "no_rules", d_model=256)
    assert ModelConfig.from_dict(cfg.to_dict()) == cfg


def test_parameter_counts():
    """The counts quoted in the README."""
    with torch.device("meta"):
        m = ChessMindNet(make_config("base"))
    assert m.count_parameters() == pytest.approx(184.8e6, abs=0.1e6)
    assert m.count_parameters(inference_only=True) == pytest.approx(182.2e6, abs=0.1e6)
