import json

import numpy as np
import pytest
import torch

from chessmind import make_config
from chessmind.data import batch_stream, discover_shards
from chessmind.optim import MuonAdamW
from chessmind.search import Player
from chessmind.t80 import unpack_ctx
from chessmind.train import GradientGuard, TrainConfig, train


@pytest.fixture()
def data(tmp_path, records):
    np.save(tmp_path / "train_0000.npy", records[:128])
    np.save(tmp_path / "train_0001.npy", records[128:224])
    np.save(tmp_path / "val.npy", records[224:])
    return tmp_path


def _config(**kw):
    return TrainConfig(
        **{
            **dict(
                steps=6,
                batch_size=32,
                val_every=3,
                save_every=3,
                log_every=1,
                val_positions=32,
                compile=False,
                workers=1,
            ),
            **kw,
        }
    )


def test_records_unpack(raw):
    b = unpack_ctx(raw)
    assert b["board"].max() <= 12 and b["wdl"].sum(-1).allclose(torch.ones(len(raw)))
    assert (b["pi"].sum(-1) - 1).abs().max() < 1e-3


@pytest.mark.parametrize("in_ram_gb", [1.0, 0.0])
def test_stream_resumes_at_any_batch(data, in_ram_gb):
    """The order depends only on the seed, so a resumed run sees the data it would have seen."""
    import threading

    stop, shards = threading.Event(), discover_shards([str(data)], 10**9)
    full = batch_stream(shards, 32, 0, 5, stop, in_ram_gb)
    batches = [next(full) for _ in range(12)]
    late = batch_stream(shards, 32, 9, 5, stop, in_ram_gb)
    assert all(torch.equal(next(late), b) for b in batches[9:])
    stop.set()


def test_bad_gradients_change_nothing(tiny):
    import copy

    m = copy.deepcopy(tiny)
    opt = MuonAdamW(m)
    guard = GradientGuard(opt)
    for p in m.parameters():
        p.grad = torch.randn_like(p) * 1e-3
    guard.step(torch.tensor(1.0))
    before = [p.detach().clone() for p in m.parameters()]
    for p in m.parameters():
        p.grad = torch.full_like(p, float("nan"))
    guard.step(torch.tensor(float("nan")))
    assert all(torch.equal(a, b) for a, b in zip(before, m.parameters()))
    for p in m.parameters():
        p.grad = torch.randn_like(p) * 1e-3
    guard.step(torch.tensor(1.0))
    assert guard.bad == 1 and all(p.isfinite().all() for p in m.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(before, m.parameters()))


@pytest.fixture()
def deterministic():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    yield
    torch.use_deterministic_algorithms(False)
    torch.set_num_threads(threads)


def test_interrupted_run_equals_uninterrupted_run(data, tmp_path, monkeypatch, deterministic):
    cfg = make_config("tiny", "typed_ffn")
    train(cfg, _config(), [str(data)], str(data / "val.npy"), str(tmp_path / "a"))
    import chessmind.train as T

    real, calls = T.compute_loss, []

    def crash(*a, **k):
        calls.append(1)
        if len(calls) == 5:
            raise KeyboardInterrupt
        return real(*a, **k)

    monkeypatch.setattr(T, "compute_loss", crash)
    with pytest.raises(KeyboardInterrupt):
        train(cfg, _config(), [str(data)], str(data / "val.npy"), str(tmp_path / "b"))
    monkeypatch.setattr(T, "compute_loss", real)
    train(cfg, _config(), [str(data)], str(data / "val.npy"), str(tmp_path / "b"))
    a, b = (torch.load(tmp_path / x / "ckpt_latest.pt", weights_only=False) for x in "ab")
    assert a["step"] == b["step"] == 6
    assert all(torch.equal(a["raw"][k], b["raw"][k]) and torch.equal(a["model"][k], b["model"][k]) for k in a["raw"])


def test_trained_network_plays(data, tmp_path):
    import chess

    metrics = train(make_config("tiny"), _config(steps=3), [str(data)], str(data / "val.npy"), str(tmp_path / "c"))
    assert set(metrics) == {"ce_policy", "ce_wdl", "top1"}
    lines = [json.loads(x) for x in open(tmp_path / "c" / "log.jsonl", encoding="utf-8")]
    assert any("val" in x for x in lines)
    player = Player.from_checkpoint(str(tmp_path / "c" / "ckpt_best_infer.pt"), "cpu", batch_size=8)
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
    assert player.best_move(board).move in board.legal_moves
    assert player.search(board, nodes=200).move == chess.Move.from_uci("d1d8")  # mate in one
