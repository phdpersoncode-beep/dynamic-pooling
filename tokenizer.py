"""Toy tokenizer and causal grouping rule for the three-level hierarchy.

Vocabulary: SOS, EOS, x0..x255, b1, b2, b3.

`group()` is the single source of truth for boundaries. It is causal: it looks
only at the current token and optional state and returns which levels the
current position closes:

    group(token) -> (close_1, close_2, close_3)

The default is a plain lookup table where each boundary token is a real
boundary. A custom rule may suppress those events or create events for other
tokens. A level-2 event closes levels 1 and 2; a level-3 event closes levels 1,
2 and 3, so the returned triples are cumulative.
"""

import json
import os

import torch

SOS = "SOS"
EOS = "EOS"
B1, B2, B3 = "b1", "b2", "b3"


def build_symbols(n_x=256):
    return [SOS, EOS] + [f"x{i}" for i in range(n_x)] + [B1, B2, B3]


_DEFAULT_LEVELS = {B1: 1, B2: 2, B3: 3}


# ---- named group-rule registry ------------------------------------------
# Group rules are arbitrary callables and cannot be JSON-serialized. Rules
# registered here by name *can* be persisted: the tokenizer/checkpoint stores
# the name and resolves it back to the callable on load. A raw (unregistered)
# callable still works at runtime but is saved as ``null`` and will not round
# trip -- register it if you need persistence.
_GROUP_RULES = {}


def register_group_rule(name):
    """Decorator registering a ``group_rule`` callable under ``name``."""
    def deco(fn):
        _GROUP_RULES[name] = fn
        fn._group_rule_name = name
        return fn
    return deco


def get_group_rule(name):
    if name is None:
        return None
    if name not in _GROUP_RULES:
        raise KeyError(
            f"unknown group rule {name!r}; register it with @register_group_rule")
    return _GROUP_RULES[name]


class Tokenizer:
    def __init__(self, n_x=None, group_rule=None, *, payload_symbols=None, close_levels=None):
        if payload_symbols is None:
            self.n_x = 256 if n_x is None else n_x
            self.idx2sym = build_symbols(self.n_x)
        else:
            if isinstance(payload_symbols, str):
                raise ValueError("payload_symbols must be a sequence of symbols")
            payload = list(payload_symbols)
            if n_x is not None and len(payload) != n_x:
                raise ValueError("n_x disagrees with payload_symbols")
            self.n_x = len(payload)
            self.idx2sym = [SOS, EOS, *payload, B1, B2, B3]
        if (self.n_x < 1 or any(not isinstance(s, str) or not s for s in self.idx2sym)
                or len(set(self.idx2sym)) != len(self.idx2sym)):
            raise ValueError("expected nonempty, unique symbols including reserved markers")
        self.first_payload_id = 2
        # group_rule may be a callable or the name of a registered rule.
        if isinstance(group_rule, str):
            self.group_rule_name = group_rule
            self.group_rule = get_group_rule(group_rule)
        else:
            self.group_rule = group_rule
            self.group_rule_name = getattr(group_rule, "_group_rule_name", None)
        self.sym2idx = {s: i for i, s in enumerate(self.idx2sym)}
        self.sos_id = self.sym2idx[SOS]
        self.eos_id = self.sym2idx[EOS]
        self.b1_id = self.sym2idx[B1]
        self.b2_id = self.sym2idx[B2]
        self.b3_id = self.sym2idx[B3]
        # Lookup table keyed by token id -> (c1, c2, c3).
        self._table = torch.zeros(len(self.idx2sym), 3, dtype=torch.long)
        self._close_levels = dict(close_levels or {})
        for sym, level in self._close_levels.items():
            if sym not in self.sym2idx or type(level) is not int or not 0 <= level <= 3:
                raise ValueError("close_levels must map vocabulary symbols to levels 0 through 3")
            if sym in (SOS, EOS) and level:
                raise ValueError("sequence markers must leave open groups open")
        for sym, level in self.declared_close_levels.items():
            self._table[self.sym2idx[sym], :level] = 1

    @property
    def declared_close_levels(self):
        """Symbol-to-level defaults before applying any causal callback."""
        return {**_DEFAULT_LEVELS, **self._close_levels}

    def __len__(self):
        return len(self.idx2sym)

    # ---- encode / decode -------------------------------------------------
    def encode(self, symbols):
        return [self.sym2idx[s] for s in symbols]

    def decode(self, ids):
        ids = ids.tolist() if isinstance(ids, torch.Tensor) else ids
        return [self.idx2sym[i] for i in ids]

    # ---- grouping --------------------------------------------------------
    def init_group_state(self):
        return {
            "position": 0,
            "previous_token_id": None,
            "close_counts": [0, 0, 0],
        }

    def group(self, token_id, state=None):
        """Causal grouping for a single token. Returns (c1, c2, c3) ints.

        A custom `group_rule(token_id, default_closes, state)` may replace the
        lookup result. The mutable state exposes preceding-token information
        and is updated after the rule runs, so the rule cannot see the future.
        """
        token_id = int(token_id)
        closes = tuple(self._table[token_id].tolist())
        if self.group_rule is not None:
            rule_state = state if state is not None else self.init_group_state()
            closes = tuple(self.group_rule(token_id, closes, rule_state))

        if len(closes) != 3 or any(v not in (0, 1) for v in closes):
            raise ValueError("group rule must return three binary close events")
        closes = tuple(int(v) for v in closes)
        c1, c2, c3 = closes
        if not c3 <= c2 <= c1:
            raise ValueError("group close events must be cumulative: c3 <= c2 <= c1")

        if state is not None:
            state["position"] = state.get("position", 0) + 1
            state["previous_token_id"] = token_id
            counts = state.setdefault("close_counts", [0, 0, 0])
            for level, close in enumerate(closes):
                counts[level] += close
        return closes

    def group_sequence(self, tokens, sequence_dim=-1):
        """Apply the same causal grouping rule to one or more sequences.

        `sequence_dim` identifies the time axis. Every other axis is treated as
        independent sequences with independent grouping state.
        """
        if tokens.ndim == 0:
            raise ValueError("tokens must have a sequence dimension")

        sequence_dim %= tokens.ndim
        if self.group_rule is None and type(self).group is Tokenizer.group:
            table = self._table.to(tokens.device)
            triples = table[tokens]
            return triples[..., 0], triples[..., 1], triples[..., 2]

        moved = tokens.movedim(sequence_dim, -1)
        flat = moved.reshape(-1, moved.size(-1))
        outputs = [torch.zeros_like(flat) for _ in range(3)]
        for row_index, row in enumerate(flat):
            state = self.init_group_state()
            for position, token_id in enumerate(row.tolist()):
                closes = self.group(token_id, state)
                for level, close in enumerate(closes):
                    outputs[level][row_index, position] = close

        return tuple(
            output.reshape(moved.shape).movedim(-1, sequence_dim)
            for output in outputs
        )

    # ---- persistence -----------------------------------------------------
    def to_meta(self):
        """Compact tokenizer description for embedding in a checkpoint."""
        meta = {"n_x": self.n_x, "group_rule": self.group_rule_name}
        if self.idx2sym != build_symbols(self.n_x):
            meta["payload_symbols"] = self.idx2sym[self.first_payload_id:self.b1_id]
        if self._close_levels:
            meta["close_levels"] = dict(self._close_levels)
        return meta

    @classmethod
    def from_meta(cls, meta):
        return cls(n_x=meta.get("n_x"), group_rule=meta.get("group_rule"),
                   payload_symbols=meta.get("payload_symbols"), close_levels=meta.get("close_levels"))

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({**self.to_meta(), "symbols": self.idx2sym}, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        tok = cls.from_meta(meta)
        if tok.idx2sym != meta["symbols"]:
            raise ValueError("vocabulary mismatch")
        return tok

    @classmethod
    def load_or_default(cls, path=None):
        """Load the tokenizer definition from disk, creating it on first use.

        Runtime scripts use this instead of constructing a bare ``Tokenizer()``
        so a saved definition (including a persisted group rule) is respected.
        """
        path = path or DEFAULT_DEF_PATH
        if os.path.exists(path):
            return cls.load(path)
        tok = cls()
        tok.save(path)
        return tok


DEFAULT_DEF_PATH = os.path.join("tokenizer_data", "tokenizer.json")
