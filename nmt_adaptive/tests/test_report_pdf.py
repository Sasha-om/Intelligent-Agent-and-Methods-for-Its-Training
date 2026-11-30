"""Тести PDF «Мої результати» (app/report_pdf.py): розбір тестів з бази, тренування, сам PDF."""
import random
import re

import config
from app import report_pdf
from app.pilot import make_form
from core.items import load_bank, make_item, solve

BANK = load_bank()


def _test_answer(form: str, slot: int, chosen: int, correct: bool, phase: str = "pre") -> dict:
    """Рядок test_answers так, як його повертає storage.student_data."""
    return {"phase": phase, "form": form, "slot": slot, "chosen": chosen, "correct": correct}


def test_exam_rows_rebuild_form_items() -> None:
    """Завдання тесту відтворюються з форми і слоту: умова, обраний і правильний варіанти, ✓/✗."""
    items = make_form("B", BANK)
    first, second = items[0], items[1]
    wrong = (second["answer"] + 1) % 4
    rows = report_pdf.exam_rows([_test_answer("B", 2, wrong, False), _test_answer("B", 1, first["answer"], True)], BANK)
    assert [r["n"] for r in rows] == [1, 2]
    assert rows[0] == {"n": 1, "question": first["question"], "ok": True, "chosen": first["options"][first["answer"]],
                       "right": first["options"][first["answer"]], "hint": first["explanation"]}
    assert rows[1]["chosen"] == second["options"][wrong] and rows[1]["right"] == second["options"][second["answer"]]


def test_training_counts_topics_and_explains_mistakes() -> None:
    """Тренування: правильні/усього по підтемах; для помилки (і в банку, і згенерованої) — правильна відповідь."""
    gen = make_item("monotonic", 1, random.Random(5), "gen001")
    answers = [
        {"item_id": BANK[0]["id"], "subtopic": BANK[0]["subtopic"], "params": BANK[0]["params"], "correct": True},
        {"item_id": "gen001", "subtopic": "monotonic", "params": gen["params"], "correct": False},
    ]
    topics, mistakes = report_pdf.training(answers, BANK)
    assert topics == {config.SUBTOPICS[BANK[0]["subtopic"]][1]: [1, 1], config.SUBTOPICS["monotonic"][1]: [0, 1]}
    assert mistakes == [{"question": gen["question"], "right": solve(gen)["answer"], "hint": solve(gen)["steps"][0]}]


def test_build_pdf_is_valid_and_handles_empty() -> None:
    """PDF починається з %PDF і переходить на нову сторінку, коли місце скінчилось; без відповідей — теж коректний PDF."""
    items = make_form("A", BANK)
    session = {"started_at": "2026-12-02T10:15:00", "arm": "cat",
               "test_answers": [_test_answer("A", k + 1, (it["answer"] + 1) % 4, False) for k, it in enumerate(items)],
               "answers": [{"item_id": BANK[0]["id"], "subtopic": BANK[0]["subtopic"], "params": BANK[0]["params"],
                            "correct": False}]}
    pdf = report_pdf.build_pdf({"code": "ABC123", "sessions": [session]}, BANK)
    pages = int(re.search(rb"/Count (\d+)", pdf).group(1))
    assert pdf.startswith(b"%PDF") and pages >= 2          # 12 помилок з підказками не вміщаються на 1 сторінку
    empty = report_pdf.build_pdf({"code": "ABC123", "sessions": []}, BANK)
    assert empty.startswith(b"%PDF")
