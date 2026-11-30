from hierarchy_v2 import linearize, parse_tree
from scripts.character_boundaries import EXAMPLES, character_tokenizer, run
from tokenizer import B1, B2, B3, EOS, SOS, Tokenizer


def test_character_rule_and_exact_text_roundtrip():
    text = "é ß,\t中.\r\n\v\f\u00a0!?b1"
    tok = Tokenizer.from_meta(character_tokenizer(text).to_meta())
    symbols = [SOS, *text, EOS]
    ids = tok.encode(symbols)
    assert len(ids) == len(text) + 2
    assert "".join(tok.decode(ids)[1:-1]) == text
    none, l1, l2, l3 = (0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)
    assert [tok.group(i) for i in ids] == [
        none, none, l1, none, l2, l1, none, l3, l1, l1, l1, l1, l1,
        none, none, none, none, none,
    ]
    assert [tok.group(i) for i in tok.encode([B1, B2, B3])] == [none] * 3


def test_tree_preserves_structure_across_whitespace_spellings():
    tok = character_tokenizer("red fox,blue jay.")
    symbols = [SOS, *"red\tfox,blue\njay.", EOS]
    tree = parse_tree(symbols, tok)
    assert tree == [[[list("red"), list("fox")], [list("blue"), list("jay")]]]
    assert linearize(tree, tok) == [SOS, *"red fox,blue jay.", EOS]


def test_character_text_shortening_and_cpu_cache_parity():
    report = run(EXAMPLES)
    compact, adjacent, unfinished = report["examples"]
    assert compact["tree_words"] == [[["red", "fox"], ["blue", "jay"]]]
    assert compact["close_counts"] == [4, 2, 1]
    assert compact["stack_lengths"] == [19, 5, 3, 2, 3, 5, 19]
    assert adjacent["tree_error"] == "empty leaf"
    assert adjacent["close_counts"] == [8, 3, 2]
    assert adjacent["stack_lengths"] == [26, 9, 4, 3, 4, 9, 26]
    assert "level-3 close" in unfinished["tree_error"]
    assert unfinished["close_counts"] == [3, 0, 0]
    assert unfinished["stack_lengths"] == [18, 4, 1, 1, 1, 4, 18]
    parity = report["cache_parity"]
    assert parity["lengths"] == [19, 26, 18]
    assert parity["comparisons"]["logits"] == 63
    assert parity["greedy_mismatches"] == 0
