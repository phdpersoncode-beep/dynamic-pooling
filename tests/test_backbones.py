import pytest
import torch

from inference import load_trained, untrained_model
from scripts.verify_untrained import streams, verify
from scripts.v2_rules import previous_x7
from tokenizer import Tokenizer


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA PyTorch and a GPU"))])
@pytest.mark.parametrize("backbone,attention", [("gpt2", "eager"), ("gpt2", "sdpa"), ("txl", "eager")])
def test_untrained_prefix_state_and_training(device, backbone, attention, tmp_path):
    model, _, config = untrained_model(backbone, seed=13, attention=attention, device=device)
    tok = Tokenizer(group_rule=previous_x7)
    data = streams(tok, 16).to(device)
    report = verify(model, tok, data, generation_steps=4)
    assert report["lengths"] == [16, 14, 8]
    assert report["comparisons"]["activation"] > len(data)

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    x = data[:-1]
    logits, loss = model(x, *tok.group_sequence(x, sequence_dim=0), target=data[1:])
    loss.mean().backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
    optimizer.step()
    path = tmp_path / "trained.pt"
    torch.save(dict(config=config, vocab_size=len(tok), tokenizer=tok.to_meta(),
                    state_dict=model.state_dict()), path)
    restored, saved_tok, _ = load_trained(path, device=device)
    with torch.no_grad():
        y = restored(x, *saved_tok.group_sequence(x, sequence_dim=0))
        assert not torch.equal(y, logits)
        torch.testing.assert_close(y, model.eval()(x, *tok.group_sequence(x, sequence_dim=0)),
                                   atol=0, rtol=0)


def test_verify_detects_corrupt_old_key(monkeypatch):
    model, tok, _ = untrained_model()
    step = model.step_batched

    def corrupt(state, *args, **kwargs):
        logits = step(state, *args, **kwargs)
        state["k"]["l3"][0][0, 0, 0, 0] += 1
        return logits

    monkeypatch.setattr(model, "step_batched", corrupt)
    with pytest.raises(AssertionError, match="member 0, l3, layer 0 k"):
        verify(model, tok, streams(tok, 10))


def test_alternative_payloads_preserve_ids_closes_and_checkpoint_meta(tmp_path):
    from generator import generate

    tok = Tokenizer(payload_symbols=["space", "word"], group_rule=previous_x7)
    tokens, *closes = generate(4, 20, .2, .2, .2, 42, tokenizer=tok)
    path = tmp_path / "tokens.json"
    tok.save(path)
    restored = Tokenizer.load(path)
    assert tok.encode(["SOS", "word", "b3", "space", "EOS"]) == [0, 3, 6, 2, 1]
    assert restored.idx2sym == Tokenizer.from_meta(tok.to_meta()).idx2sym == tok.idx2sym
    assert restored.group_rule is previous_x7
    assert restored.decode(tok.encode(["space", "b1", "word"])) == ["space", "b1", "word"]
    for actual, expected in zip(closes, restored.group_sequence(tokens)):
        assert torch.equal(actual, expected)
    with pytest.raises(ValueError, match="unique"):
        Tokenizer(payload_symbols=["word", "SOS"])


def test_whitespace_close_table_drives_stream_and_full_inference(tmp_path):
    from hourglass import HourglassLM
    from inference import greedy_decode_cached_batched, greedy_decode_naive

    tok = Tokenizer(payload_symbols=["word", " ", "\n", "\n\n"],
                    close_levels={" ": 1, "\n": 2, "\n\n": 3, "b1": 0})
    path = tmp_path / "whitespace.json"
    tok.save(path)
    tok = Tokenizer.load(path)
    symbols = ["SOS", "word", " ", "b1", "\n", "word", "\n\n"]
    data = torch.tensor(tok.encode(symbols))[:, None]
    closes = tok.group_sequence(data, sequence_dim=0)
    triples = torch.stack(closes, -1)[:, 0].tolist()
    assert triples == [[0,0,0], [0,0,0], [1,0,0], [0,0,0], [1,1,0], [0,0,0], [1,1,1]]
    torch.manual_seed(27)
    model = HourglassLM(len(tok), 2, 16, 8, 32, backbone="gpt2").eval()
    with torch.no_grad():
        torch.testing.assert_close(model.cached_forward(data, *closes), model(data, *closes))
    naive = greedy_decode_naive(model, tok, data, 6)
    for mode in ("parallel", "stream"):
        cached = greedy_decode_cached_batched(model, tok, data, 6, prefill=mode)
        assert all(torch.equal(a, b) for a, b in zip(naive, cached))


@torch.no_grad()
def test_gpt2_context_includes_coarse_null_and_rejects_overflow_before_append():
    from hourglass import HourglassLM
    from prefill import prefill_batched

    tok = Tokenizer()
    model = HourglassLM(len(tok), 2, 16, 8, 32, backbone="gpt2", max_tokens=4).eval()
    data = torch.full((5, 1), tok.b3_id)
    c = tok.group_sequence(data, sequence_dim=0)
    _, state = prefill_batched(model, data[:3], *(x[:3] for x in c))
    logits = model.step_batched(state, data[3], *(x[3] for x in c))
    expected = model(data[:4], *(x[:4] for x in c))
    torch.testing.assert_close(logits, expected[-1:])
    assert state['fill']['l3'] == 5
    fills = state['fill'].copy()
    with pytest.raises(ValueError, match="max_tokens"):
        model.step_batched(state, data[4], *(x[4] for x in c))
    assert state['fill'] == fills and state['steps'] == 4
    with pytest.raises(ValueError, match="max_tokens"):
        model(data, *c)
