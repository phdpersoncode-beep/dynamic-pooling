"""Exercise the three-level DSL on raw characters with an untrained CPU GPT-2."""
import argparse
import json
import string

import torch
from torch.nn.utils.rnn import pad_sequence

from hierarchy_v2 import parse_tree
from hourglass import HourglassLM
from scripts.verify_untrained import verify
from tokenizer import B1, B2, B3, EOS, SOS, Tokenizer


EXAMPLES = ("red fox,blue jay.", "red fox, blue jay.  Fin.", "café\tau\u00a0lait\nici")


def character_tokenizer(corpus):
    """Fit one vocabulary for all examples. Space is the canonical L1 delimiter."""
    chars = set(corpus) | set(string.whitespace + ",.")
    alphabet = [" ", *sorted(chars - {" "})]
    levels = {char: 1 for char in alphabet if char.isspace()}
    levels.update({",": 2, ".": 3, B1: 0, B2: 0, B3: 0})
    return Tokenizer(payload_symbols=alphabet, close_levels=levels)


@torch.inference_mode()
def run(texts):
    tok = character_tokenizer("".join(texts))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model = HourglassLM(len(tok), n_head=2, d_model=16, d_head=8, d_inner=32,
                            backbone="gpt2").eval()

    rows, examples = [], []
    for text in texts:
        symbols = [SOS, *text, EOS]
        ids = torch.tensor(tok.encode(symbols))
        rows.append(ids)
        closes = tok.group_sequence(ids)
        trace = {}
        model(ids[:, None], *(c[:, None] for c in closes), _trace=trace)
        example = {
            "text": text,
            "close_counts": [int(c.sum()) for c in closes],
            "stack_lengths": [len(trace[k]) for k in ("h0", "h1", "h2", "h3", "e2", "f1", "g0")],
        }
        try:
            tree = parse_tree(symbols, tok)
        except ValueError as exc:
            example["tree_error"] = str(exc)
        else:
            example["tree_words"] = [[["".join(leaf) for leaf in clause] for clause in sentence]
                                     for sentence in tree]
        examples.append(example)

    data = pad_sequence(rows, padding_value=tok.eos_id)
    return {"examples": examples, "cache_parity": verify(model, tok, data)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("texts", nargs="*", help="one short raw text per argument")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(run(args.texts or EXAMPLES), indent=2))
