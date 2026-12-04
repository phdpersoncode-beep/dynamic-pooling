import pytest
import torch

from scripts.d2_copy_span import datasets, fixtures, region_start, score
from tokenizer import Tokenizer


@pytest.mark.parametrize('task', ['l2_copy', 'l3_copy'])
def test_span_extension_and_cross_keep_the_prescribed_source_and_noise(task):
    tok = Tokenizer()
    groups = fixtures(task, tok)
    for span in (2, 3):
        views = datasets(task, groups, span)
        for trained, heldout, crossed in zip(views['train_paired'], views['test'], views['train_source_test_noise']):
            start = region_start(task, trained)
            end_source = trained.index('b1' if task == 'l2_copy' else 'b2') + 1
            assert crossed[:end_source] == trained[:end_source]
            assert crossed[end_source:start] == heldout[end_source:start]
            assert crossed[start:] == trained[start:]
            target = crossed[start:-2]
            assert len(target) == (span if task == 'l2_copy' else 2 * span + 1)
            if task == 'l3_copy':
                assert target[span] == 'b1'


def test_first_error_counts_internal_boundary_and_uses_generated_history():
    tok = Tokenizer()
    seq = fixtures('l3_copy', tok)['test'][0]['symbols']
    start = region_start('l3_copy', seq)
    wrong = tok.sym2idx['x255']

    def model(prefix, *events):
        step = len(prefix) - start
        target = tok.encode([seq[start + step]])[0]
        logits = torch.zeros(1, 3, len(tok))
        logits[:, :, target] = 1
        if step == 0:
            logits[0, 0, wrong] = 2
        if step == 1:
            assert prefix[-1, 0] == wrong
        if step == 2:
            assert seq[start + step] == 'b1'
            logits[0, 1, wrong] = 2
        return logits

    assert score(model, 'l3_copy', [seq] * 3, tok) == dict(n=3, exact=1, first_errors='1 0 1 0 0')
