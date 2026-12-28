import random

import pytest

from scripts.hf_self_data import build_rows, clean_solution, parse_args, select_solutions

WORKING = "First add ten and eight to get the total."
REF = "18"


def test_clean_solution_marker_correct_drops_rambling():
    text = f"  {WORKING}\n#### 18\nWait, maybe the answer is 19 instead."
    out = clean_solution(text, "stop", REF)
    assert out == f"{WORKING}\n#### 18"
    assert out.endswith(f"\n#### {REF}")


def test_clean_solution_marker_wrong():
    text = f"{WORKING}\n#### 17"
    assert clean_solution(text, "stop", REF) is None


def test_clean_solution_marker_wrong_but_last_number_right():
    text = f"{WORKING}\n#### 17\nOn second thought the total is 18"
    assert clean_solution(text, "stop", REF) is None


def test_clean_solution_no_marker_correct_stop():
    text = f"{WORKING} So the total is 18"
    out = clean_solution(text, "stop", REF)
    assert out == f"{text}\n#### {REF}"
    assert out.endswith(f"\n#### {REF}")


def test_clean_solution_no_marker_correct_but_length():
    text = f"{WORKING} So the total is 18"
    assert clean_solution(text, "length", REF) is None


def test_clean_solution_empty_working():
    assert clean_solution("#### 18", "stop", REF) is None
    assert clean_solution("too short\n#### 18", "stop", REF) is None


def test_clean_solution_comma_reference():
    working = "The town counted every resident in the census."
    text = f"{working}\n#### 1,234"
    out = clean_solution(text, "stop", "1234")
    assert out == f"{working}\n#### 1234"
    assert "1,234" not in out.split("####")[-1]
    assert out.endswith("\n#### 1234")


def test_clean_solution_trailing_period_on_marker():
    text = f"{WORKING}\n#### 18."
    out = clean_solution(text, "stop", REF)
    assert out == f"{WORKING}\n#### 18"
    assert not out.endswith(".")
    assert out.endswith(f"\n#### {REF}")


def test_select_solutions_drops_duplicates_and_returns_k():
    solutions = ["same  answer", "same answer", "other unique solution here"]
    picked = select_solutions(solutions, 2, random.Random(0))
    assert len(picked) == 2
    assert len({" ".join(s.split()) for s in picked}) == 2


def test_select_solutions_cycles_when_fewer_than_k():
    solutions = ["alpha solution text here", "beta solution text here"]
    picked = select_solutions(solutions, 5, random.Random(1))
    assert len(picked) == 5
    assert set(picked) <= set(solutions)
    assert picked[0] == picked[2] == picked[4] or picked[1] == picked[3]


def test_select_solutions_empty():
    assert select_solutions([], 4, random.Random(0)) == []


def test_select_solutions_deterministic_for_seed():
    solutions = ["one unique solution text", "two unique solution text", "three unique solution"]
    a = select_solutions(solutions, 3, random.Random(42))
    b = select_solutions(solutions, 3, random.Random(42))
    c = select_solutions(solutions, 3, random.Random(43))
    assert a == b
    assert a != c


def test_build_rows_leaves_out_unsolved_problems():
    raw = [
        {
            "index": 0,
            "question": "What is 10+8?",
            "reference": "18",
            "completions": [
                {"text": f"{WORKING}\n#### 18", "finish_reason": "stop", "n_tokens": 12},
                {"text": f"{WORKING}\n#### 17", "finish_reason": "stop", "n_tokens": 12},
            ],
        },
        {
            "index": 1,
            "question": "What is 1+1?",
            "reference": "2",
            "completions": [
                {"text": "I think the sum of one and one is 3.", "finish_reason": "stop", "n_tokens": 10},
            ],
        },
    ]
    rows, stats = build_rows(raw, 4, 42)
    assert stats["problems"] == 2
    assert stats["problems_with_solution"] == 1
    assert len(rows) == 4
    assert {row["index"] for row in rows} == {0}
    assert all(row["answer"].endswith("\n#### 18") for row in rows)


def test_parse_args_requires_positive_temperature_for_many_samples(tmp_path):
    with pytest.raises(SystemExit):
        parse_args(["--out-dir", str(tmp_path), "--num-samples", "2", "--temperature", "0"])
    args = parse_args(["--out-dir", str(tmp_path)])
    assert args.num_samples == 16
    assert args.per_problem == 4
    assert args.chunk == 1500
