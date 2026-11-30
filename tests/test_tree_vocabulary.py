"""The serialized tree and the inference cache must observe the same close events."""
import json

import pytest
import torch

from hierarchy_v2 import CONTRACT, fingerprint, linearize, load_dataset, parse_tree, save_dataset, validate
from hourglass import HourglassLM
from scripts.verify_untrained import verify
from tokenizer import Tokenizer, register_group_rule


def punctuation():
    return Tokenizer(payload_symbols=["A", "B", ",", ";", ".", "\n"],
                     close_levels={",": 1, ";": 1, ".": 2, "\n": 3, "b1": 0})


TREE = [[[["A"], ["B"]], [["A"]]]]
SYMBOLS = ["SOS", "A", ",", "B", ".", "A", "\n", "EOS"]


def test_punctuation_roundtrip_and_gpt2_shortening(tmp_path):
    tok = punctuation()
    assert linearize(TREE, tok) == SYMBOLS
    assert parse_tree(SYMBOLS, tok) == TREE
    for end in range(1, len(SYMBOLS) + 1):
        assert validate(SYMBOLS[:end], complete=False, tokenizer=tok)

    alias = linearize(TREE, tok, close_symbols={1: ";"})
    assert alias[2] == ";"
    path = tmp_path / "trees.json"
    examples = [{"symbols": alias, "tree": TREE}]
    save_dataset(path, examples, tok.to_meta())
    loaded = load_dataset(path)
    assert loaded["examples"] == examples
    tok = Tokenizer.from_meta(loaded["tokenizer"])
    assert parse_tree(loaded["examples"][0]["symbols"], tok) == TREE

    # Process two trees with different close schedules. Freeze the shorter row at EOS.
    short = linearize([[[["A", "B"]]]], tok)
    data = torch.tensor([tok.encode(row) for row in (alias, short + ["EOS"] * (len(alias) - len(short)))]).T
    torch.manual_seed(19)
    model = HourglassLM(len(tok), 2, 16, 8, 32, backbone="gpt2", max_tokens=32).eval()
    with torch.no_grad():
        trace = {}
        x = data[:, :1]
        model(x, *tok.group_sequence(x, sequence_dim=0), _trace=trace)
        assert [len(trace[k]) for k in ("h0", "h1", "h2", "h3", "e2", "f1", "g0")] == [8, 4, 3, 2, 3, 4, 8]
    report = verify(model, tok, data, generation_steps=3)
    assert report["lengths"] == [8, 5] and report["greedy_mismatches"] == 0


@register_group_rule("tree-test-after-A-v1")
def close_after_a(token, default, state):
    # A and ~ have IDs 2 and 3. The same ~ is payload in every other context.
    if token == 3 and state["previous_token_id"] == 2:
        return (1, 1, 1)
    return default


def test_context_dependent_delimiter_and_suppressed_b1(tmp_path):
    tok = Tokenizer(payload_symbols=["A", "~"], close_levels={"b1": 0}, group_rule=close_after_a)
    symbols = ["SOS", "~", "b1", "A", "~", "EOS"]
    tree = parse_tree(symbols, tok)
    assert tree == [[[["~", "b1", "A"]]]]
    assert linearize(tree, tok, close_symbols={3: "~"}) == symbols
    path = tmp_path / "stateful.json"
    save_dataset(path, [{"tree": tree, "symbols": symbols}], tok.to_meta())
    assert load_dataset(path)["examples"][0]["tree"] == tree
    with pytest.raises(ValueError, match="closes level 0, expected 3"):
        linearize([[[["~"]]]], tok, close_symbols={3: "~"})


def test_invalid_tree_or_unrepresentable_schedule_fails(tmp_path):
    tok = punctuation()
    for symbols in (["SOS", "A", ".", "EOS"], ["SOS", ",", "\n", "EOS"], ["SOS", "x0", "\n", "EOS"]):
        with pytest.raises(ValueError):
            parse_tree(symbols, tok)
    with pytest.raises(ValueError, match="expected 0"):
        linearize([[[[","]]]], tok)
    with pytest.raises(ValueError, match="no closing symbol for level 3"):
        linearize([[[["x0"]]]], Tokenizer(close_levels={"b3": 0}))
    with pytest.raises(ValueError, match="stored tree"):
        save_dataset(tmp_path / "wrong.json", [{"symbols": SYMBOLS, "tree": []}], tok.to_meta())


def test_legacy_dataset_with_literal_tokens_and_renamed_vocabulary(tmp_path):
    meta = Tokenizer(payload_symbols=["word", "x1"]).to_meta()
    payload = {"contract": CONTRACT, "tokenizer": meta, "examples": [{"symbols": ["SOS", "x1", "b3", "EOS"]}]}
    path = tmp_path / "old.json"
    path.write_text(json.dumps({**payload, "sha256": fingerprint(payload)}))
    assert load_dataset(path) == payload
    payload["examples"][0]["symbols"][1] = "word"
    path.write_text(json.dumps({**payload, "sha256": fingerprint(payload)}))
    with pytest.raises(ValueError, match="unexpected vocabulary symbol"):
        load_dataset(path)
