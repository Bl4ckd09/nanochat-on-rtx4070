import json
import math

import pytest

from scripts.hf_gsm8k_eval import (
    build_prompt,
    final_answer_lenient,
    final_answer_strict,
    finite_or_none,
    majority_answer,
    parse_args,
    pass_at_k,
    strip_annotations,
)


def test_strip_annotations_removes_calculator_tags():
    text = "Weng earns 12/60 = $<<12/60=0.2>>0.2 per minute.\n#### 10"
    assert strip_annotations(text) == "Weng earns 12/60 = $0.2 per minute.\n#### 10"
    assert "<<" not in strip_annotations(text)


def test_few_shot_prompt_formats_shots_and_hides_target_answer():
    shots = [("What is 1+1?", "1+1 = <<1+1=2>>2\n#### 2")]
    prompt = build_prompt("What is 2+2?", shots)
    assert prompt == "Question: What is 1+1?\nAnswer: 1+1 = 2\n#### 2\n\nQuestion: What is 2+2?\nAnswer:"
    assert prompt.endswith("Answer:")
    assert "#### 4" not in prompt
    assert "<<" not in prompt


def test_zero_shot_prompt_includes_instruction():
    prompt = build_prompt("What is 2+2?", [])
    assert prompt.startswith(
        'Solve the problem step by step. End with the final answer on its own line as "#### <number>".\n\n'
    )
    assert prompt.endswith("Question: What is 2+2?\nAnswer:")
    assert "#### 4" not in prompt


@pytest.mark.parametrize(("text", "strict", "lenient"), [
    ("so the total is 18\n#### 18", "18", 18.0),
    ("so the total is 18\n#### 17", "17", 17.0),
    ("so the total is 18", None, 18.0),
    ("the total is 1,234", None, 1234.0),
    ("the total is $18.", None, 18.0),
    ("the change is -5 dollars", None, -5.0),
    ("#### -5", "-5", -5.0),
    ("the total is 18.00", None, 18.0),
    ("#### 18.00", "18.00", 18.0),
    ("", None, None),
])
def test_strict_and_lenient_answers(text, strict, lenient):
    assert final_answer_strict(text) == strict
    got = final_answer_lenient(text)
    if lenient is None:
        assert got is None
    else:
        assert got == pytest.approx(lenient)


@pytest.mark.parametrize(("n", "c", "k", "expected"), [
    (16, 0, 1, 0.0),
    (16, 16, 1, 1.0),
    (16, 4, 1, 0.25),
    (16, 0, 16, 0.0),
    (16, 16, 16, 1.0),
    (4, 1, 1, 0.25),
])
def test_pass_at_k_edges(n, c, k, expected):
    assert pass_at_k(n, c, k) == pytest.approx(expected)


def test_settings_parsing_accepts_triples(tmp_path):
    args = parse_args(["--out-dir", str(tmp_path), "--settings", "4:1:0,4:16:1,0:16:1"])
    assert args.settings == [(4, 1, 0.0), (4, 16, 1.0), (0, 16, 1.0)]


@pytest.mark.parametrize("spec", [
    "-1:1:0",
    "4:0:1",
    "4:1:nan",
    "4:1:inf",
    "4:1:-0.5",
    "4:16:0",
    "4:1",
    "4:x:1",
])
def test_settings_parsing_rejects_bad_values(tmp_path, spec):
    with pytest.raises(SystemExit):
        parse_args(["--out-dir", str(tmp_path), "--settings", spec])


@pytest.mark.parametrize(("preds", "expected"), [
    ([1.0, 2.0, 1.0], 1.0),
    ([2.0, 1.0, 2.0, 1.0], 2.0),
    ([None, None, 3.0, None], 3.0),
    ([None, None], None),
    ([], None),
])
def test_majority_answer(preds, expected):
    assert majority_answer(preds) == expected


def test_long_digit_completion_stored_as_none_and_json_safe():
    pred = final_answer_lenient("9" * 400)
    assert pred is not None and not math.isfinite(pred)
    stored = finite_or_none(pred)
    assert stored is None
    json.dumps({"preds": [stored]}, allow_nan=False)
