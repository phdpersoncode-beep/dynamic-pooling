import pytest
import torch

from hourglass import STACK_NAMES
from inference import eos_lengths, greedy_decode_cached_batched, greedy_decode_naive, load_trained, logit_tolerance
from test_v2_semantics import tiny
from tokenizer import Tokenizer


# overfit32 naturally emits EOS after 4, 14 and 6 generated tokens.
PROMPTS = [
    'SOS b2 b1 b2 x178 x170 x198',
    'SOS x95 x47 x22 x53 b2 x212',
    'SOS EOS x9 b1 x7 b3 x0',
    'SOS x122 x243 x97 x141 b1 x214',
]


DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA hardware unavailable'))]


def batch(tok, prompts):
    return torch.tensor([tok.encode(s.split()) for s in prompts]).T.contiguous()


@pytest.mark.parametrize('prefill', ['stream', 'parallel'])
@pytest.mark.parametrize('prompt_eos', [False, True])
@pytest.mark.parametrize('device', DEVICES)
def test_staggered_generated_eos_and_model_batch_width(monkeypatch, prefill, prompt_eos, device):
    model, tok, _ = load_trained('checkpoints/overfit32.pt', device=device)
    prompts = PROMPTS if prompt_eos else [PROMPTS[i] for i in (0, 1, 3)]
    data = batch(tok, prompts).to(device)
    naive = greedy_decode_naive(model, tok, data, 20)
    assert eos_lengths(naive[0], tok.eos_id).tolist() == ([11, 21, 2, 13] if prompt_eos else [11, 21, 13])
    step, widths, logits = model.step_batched, [], []

    def measured(state, tokens, *args, **kwargs):
        assert state['bsz'] == tokens.numel()
        widths.append(tokens.numel())
        result = step(state, tokens, *args, **kwargs)
        logits.append(result[0])
        return result

    monkeypatch.setattr(model, 'step_batched', measured)
    dense = greedy_decode_cached_batched(model, tok, data, 20, prefill=prefill)
    assert all(torch.equal(a, b) for a, b in zip(dense, naive))
    dense_prefill = len(data) if prefill == 'stream' or prompt_eos else 0
    assert widths == [len(prompts)] * (dense_prefill + 13)
    dense_logits = logits[dense_prefill:]
    widths.clear()
    logits.clear()
    compact = greedy_decode_cached_batched(model, tok, data, 20, prefill=prefill, compact_finished=True)
    assert all(torch.equal(a, b) for a, b in zip(compact, naive))
    prefill_steps = len(data) if prefill == 'stream' else 0
    assert widths == [3] * (prefill_steps + 3) + [2] * 2 + [1] * 8

    # Check pre-softmax survivor logits on identical full histories, including
    # transitions immediately after EOS. EOS padding is present only in dense.
    with torch.inference_mode():
        for i, compact_row in enumerate(logits[prefill_steps:]):
            end = len(data) + i + 1
            prefix = naive[0][:end]
            live = ~(prefix == tok.eos_id).any(0)
            reference = model(prefix, *(c[:end] for c in naive[1:]))[-1, live]
            bound = logit_tolerance(reference.dtype, reference.abs().max())
            for mode, actual in [('dense', dense_logits[i][live]), ('compact', compact_row)]:
                error = (actual - reference).abs().max().item()
                assert error <= bound, (mode, prefill, end, live.tolist(), error, bound)


@pytest.mark.parametrize('prefill', ['stream', 'parallel'])
def test_stateful_rule_follows_its_request_after_middle_and_early_removals(monkeypatch, prefill):
    model, _, _ = load_trained('checkpoints/overfit32.pt')

    def rule(token, default, state):
        if state['position'] == 1:
            state['promote'] = token == tok.sym2idx['x95']
        if state.get('promote') and state['position'] >= 11 and default == (0, 0, 0):
            return (1, 1, 1)
        return default

    tok = Tokenizer(group_rule=rule)
    data = batch(tok, PROMPTS)
    expected = greedy_decode_naive(model, tok, data, 20)
    dense = greedy_decode_cached_batched(model, tok, data, 20, prefill=prefill)
    assert all(torch.equal(a, b) for a, b in zip(dense, expected))
    end = eos_lengths(expected[0], tok.eos_id)
    step = model.step_batched
    pos = 0 if prefill == 'stream' else len(data)
    saw_promoted = False

    def checked(state, tokens, *events, **kwargs):
        nonlocal pos, saw_promoted
        # The oracle includes the first EOS; the cache never needs to consume it.
        live = end > max(pos + 1, len(data))
        # eos_lengths also returns T if no EOS was produced. The last emitted
        # token is never consumed, so that convention gives the same live set.
        assert torch.equal(tokens, expected[0][pos, live])
        for actual, oracle in zip(events, expected[1:]):
            assert torch.equal(actual, oracle[pos, live])
        if pos >= 11:
            saw_promoted |= bool(((tokens < tok.b1_id) & (events[2] == 1)).any())
        pos += 1
        return step(state, tokens, *events, **kwargs)

    monkeypatch.setattr(model, 'step_batched', checked)
    actual = greedy_decode_cached_batched(model, tok, data, 20, prefill=prefill, compact_finished=True)
    assert saw_promoted
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))


@pytest.mark.parametrize('stop,steps,prompts', [
    (True, 0, PROMPTS), (True, 3, [PROMPTS[2]] * 2),
    (True, 3, [PROMPTS[1], PROMPTS[3]]), (True, 10, [PROMPTS[0]] * 2),
    (False, 10, PROMPTS),
])
def test_empty_or_unchanged_active_set(monkeypatch, stop, steps, prompts):
    model, tok, _ = load_trained('checkpoints/overfit32.pt')
    data = batch(tok, prompts)
    expected = greedy_decode_naive(model, tok, data, steps, stop)

    def unexpected(*args, **kwargs):
        pytest.fail('unexpected cache allocation or compaction')

    monkeypatch.setattr(model, '_retain_batch_rows', unexpected)
    if not steps or (data == tok.eos_id).any(0).all():
        monkeypatch.setattr(model, 'init_state_batched', unexpected)
    actual = greedy_decode_cached_batched(model, tok, data, steps, stop, compact_finished=True)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))


@pytest.mark.parametrize('device', DEVICES)
@torch.no_grad()
def test_survivor_cache_gaps_and_growth_against_dense_and_full_prefix(device):
    model, tok = tiny(layers=(2, 1, 0, 1, 2, 1, 1)).to(device), Tokenizer()
    data = batch(tok, ['SOS b1 x2 b3 x3 b2 x4 x5 b1 x6 b3 b3',
                       'SOS b3 b3 b3 b3 b3 b3 b3 b3 b3 b3 b3',
                       'SOS x2 b2 x3 b1 x4 x5 b3 b1 b3 b1 b3']).to(device)
    events = tok.group_sequence(data, sequence_dim=0)
    dense = model.init_state_batched(3, max_len=2)
    compact = model.init_state_batched(3, max_len=2)
    ids = torch.arange(3, device=device)
    for t, row in enumerate(data):
        if t == 5:
            ids = torch.tensor([0, 2], device=device)
            model._retain_batch_rows(compact, ids)
        active = torch.zeros(3, dtype=torch.bool, device=device)
        active[ids] = True
        model.step_batched(dense, row, *(c[t] for c in events), active=active)
        logit = model.step_batched(compact, row[ids], *(c[t, ids] for c in events))
        naive = model(data[:t+1], *(c[:t+1] for c in events))
        torch.testing.assert_close(logit, naive[-1:, ids], rtol=0, atol=1e-12)
        if t >= 5:
            assert compact['bsz'] == 2
            for name in STACK_NAMES:
                assert compact['fill'][name] == dense['fill'][name]
                n = dense['fill'][name]
                mask = dense['valid'][name][:n, ids]
                assert torch.equal(compact['valid'][name][:n], mask)
                for store in ('k', 'v'):
                    for kept, full in zip(compact[store][name], dense[store][name]):
                        torch.testing.assert_close(kept[:n][mask], full[:n, ids][mask], rtol=0, atol=1e-12)
            for key in ('l1_sum', 'l2_sum', 'l3_sum', 'h3_last', 'e2_last', 'f1_last'):
                torch.testing.assert_close(compact[key], dense[key][:, ids], rtol=0, atol=1e-12)
            for key in ('l1_cnt', 'l2_cnt', 'l3_cnt'):
                assert torch.equal(compact[key], dense[key][ids])
