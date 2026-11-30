"""Versioned, nonempty trees. Pooling semantics are unchanged from v1."""
import hashlib
import json
import random
from pathlib import Path

import torch

from tokenizer import EOS, SOS, Tokenizer

CONTRACT = {
    "version": 2, "grammar": "nonempty-tree-v2", "rule": "literal-cumulative-v1",
    "pooling": "original-inclusive-equal-child-v1", "eos": "stop-without-flush",
}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _levels(symbols, tokenizer):
    """Observe the same events as the model, starting with fresh sequence state."""
    try:
        ids = tokenizer.encode(symbols)
    except (TypeError, KeyError) as exc:
        raise ValueError(f"unexpected vocabulary symbol: {exc}") from exc
    c1, c2, c3 = tokenizer.group_sequence(torch.tensor(ids, dtype=torch.long))
    return (c1 + c2 + c3).tolist()


def linearize(tree, tokenizer=None, *, close_symbols=None):
    """Encode a tree, choosing the first declared closer per level in ID order.

    close_symbols can override the spelling for any level, including a closer
    supplied by a causal rule. Every emitted event is checked in context.
    """
    if not tree:
        raise ValueError("a tree needs a top-level group")
    tok = tokenizer if tokenizer is not None else Tokenizer()
    closers = {}
    declared = tok.declared_close_levels
    for symbol in tok.idx2sym:
        level = declared.get(symbol, 0)
        if level:
            closers.setdefault(level, symbol)
    for level, symbol in (close_symbols or {}).items():
        if type(level) is not int or level not in (1, 2, 3):
            raise ValueError("close_symbols keys must be levels 1 through 3")
        if not isinstance(symbol, str) or symbol not in tok.sym2idx or symbol in (SOS, EOS):
            raise ValueError("close_symbols must map levels 1 through 3 to vocabulary tokens")
        closers[level] = symbol

    symbols = [SOS]
    expected = [0]
    for top in tree:
        if not top:
            raise ValueError("a top-level group needs children")
        for p, parent in enumerate(top):
            if not parent:
                raise ValueError("a parent needs leaves")
            for i, leaf in enumerate(parent):
                if not leaf or isinstance(leaf, str) or any(x in (SOS, EOS) for x in leaf):
                    raise ValueError("a leaf needs payload symbols")
                level = 1 if i + 1 < len(parent) else 2 if p + 1 < len(top) else 3
                if level not in closers:
                    raise ValueError(f"no closing symbol for level {level}")
                symbols.extend(leaf)
                symbols.append(closers[level])
                expected.extend([0] * len(leaf))
                expected.append(level)
    symbols.append(EOS)
    expected.append(0)
    for i, (actual, want) in enumerate(zip(_levels(symbols, tok), expected)):
        if actual != want:
            raise ValueError(f"token {i} {symbols[i]!r} closes level {actual}, expected {want}")
    return symbols


_PAYLOADS = frozenset(f"x{i}" for i in range(256))


def is_payload(symbol):
    """Payload spelling for the fixed v2 learning tasks."""
    return isinstance(symbol, str) and symbol in _PAYLOADS


def _read_tree(symbols, tokenizer, complete):
    if not symbols or symbols[0] != SOS:
        raise ValueError("expected initial SOS")
    tok = tokenizer if tokenizer is not None else Tokenizer()
    levels = _levels(symbols, tok)
    if levels[0]:
        raise ValueError("SOS cannot close a group in the tree grammar")
    tree, top, parent, leaf = [], [], [], []
    for i in range(1, len(symbols)):
        symbol, level = symbols[i], levels[i]
        if symbol == EOS:
            if i != len(symbols) - 1 or levels[i - 1] != 3 or level:
                raise ValueError("EOS must follow a final level-3 close and leave groups open")
        elif symbol == SOS:
            raise ValueError("unexpected SOS inside tree")
        elif level == 0:
            leaf.append(symbol)
        else:
            if not leaf:
                raise ValueError("empty leaf")
            parent.append(leaf)
            leaf = []
            if level >= 2:
                top.append(parent)
                parent = []
            if level == 3:
                tree.append(top)
                top = []
    if complete and symbols[-1] != EOS:
        raise ValueError("complete examples must end in a level-3 close and EOS")
    return tree


def validate(symbols, complete=True, *, tokenizer=None):
    """Check a complete tree or an open prefix using its tokenizer's close events."""
    _read_tree(symbols, tokenizer, complete)
    return True


def parse_tree(symbols, tokenizer=None):
    """Recover nested payload lists. Boundary spellings remain in the token stream."""
    return _read_tree(symbols, tokenizer, complete=True)


def random_tree(seed, top_count=2, max_parents=3, max_leaves=3, max_payload=5, n_x=16):
    rng = random.Random(seed)
    return [[[ [f"x{rng.randrange(n_x)}" for _ in range(rng.randint(1, max_payload))]
               for _ in range(rng.randint(1, max_leaves))]
             for _ in range(rng.randint(1, max_parents))] for _ in range(top_count)]


def task_example(task, seed, motif_length=2, distractors=1, n_x=16, distractor_length=None):
    """Fixed child counts make recall timing observable without new cue tokens.

    Returns symbols, prediction target roles, and source motif identity.
    Roles align to symbol positions (not shifted input positions).
    """
    rng = random.Random(seed)
    motif = lambda: [f"x{rng.randrange(n_x)}" for _ in range(motif_length)]
    noise = lambda: [f"x{rng.randrange(n_x)}" for _ in range(distractor_length or motif_length)]
    source = motif()
    if task == "l1_repeat":
        source = source[:2]
        tree = [[[[symbol] * (motif_length + 2) for symbol in source]]]
    elif task == "l2_copy":
        tree = [[[source] + [noise() for _ in range(distractors)] + [source.copy()]]]
    elif task == "l3_copy":
        source = [source, motif()]
        tree = [[source] + [[noise(), noise()] for _ in range(distractors)] +
                [[leaf.copy() for leaf in source]]]
    else:
        raise ValueError(f"unknown task {task}")
    symbols = linearize(tree)
    roles = ["boundary" if s.startswith("b") else "eos" if s == "EOS" else "source"
             for s in symbols]
    if task == "l1_repeat":
        for i in range(2, len(symbols) - 2):
            if is_payload(symbols[i]) and is_payload(symbols[i - 1]):
                roles[i] = "copy"
    else:
        begin = max(i for i, s in enumerate(symbols) if s == ("b1" if task == "l2_copy" else "b2")) + 1
        for i in range(begin, len(symbols) - 2):
            if is_payload(symbols[i]):
                roles[i] = "copy"
    return {"symbols": symbols, "roles": roles, "source_id": fingerprint(source),
            "tree": tree, "seed": seed, "task": task}


def _dataset_contract(meta):
    if (meta.get("payload_symbols") or meta.get("close_levels") or meta.get("group_rule")
            or (meta.get("n_x") or 256) > 256):
        return {**CONTRACT, "rule": "tokenizer-cumulative-v1"}
    return CONTRACT


def _validate_examples(examples, meta):
    tok = Tokenizer.from_meta(meta)
    for example in examples:
        tree = parse_tree(example["symbols"], tok)
        if "tree" in example and json.dumps(tree) != json.dumps(example["tree"]):
            raise ValueError("stored tree disagrees with token stream")


def save_dataset(path, examples, tokenizer_meta):
    _validate_examples(examples, tokenizer_meta)
    payload = {"contract": _dataset_contract(tokenizer_meta), "tokenizer": tokenizer_meta,
               "examples": examples}
    payload["sha256"] = fingerprint(payload)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2) + "\n")


def load_dataset(path):
    payload = json.loads(Path(path).read_text())
    digest = payload.pop("sha256")
    if fingerprint(payload) != digest:
        raise ValueError("dataset hash mismatch")
    meta = payload["tokenizer"]
    if payload["contract"] != _dataset_contract(meta):
        # Older writers also used the reference contract for renamed vocabularies.
        if payload["contract"] != CONTRACT or meta.get("close_levels") or meta.get("group_rule"):
            raise ValueError("dataset semantic contract mismatch")
        for example in payload["examples"]:
            validate(example["symbols"])
    _validate_examples(payload["examples"], meta)
    return payload
