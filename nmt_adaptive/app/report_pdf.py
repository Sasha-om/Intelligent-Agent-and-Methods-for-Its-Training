"""PDF «Мої результати» для учня: тести з розбором, тренування по темах і помилки (замість JSON-експорту).

Малюється matplotlib (вона вже є в залежностях) — нових бібліотек не треба; шрифт DejaVu Sans має кирилицю.
Дані беруться з бази (storage.student_data), тож PDF однаковий і після перезапуску застосунку.
Модуль не імпортує streamlit.
"""
import io
import textwrap
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42      # шрифт TrueType у PDF: текст можна виділити й шукати
import matplotlib.pyplot as plt                        # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages   # noqa: E402

import config                                          # noqa: E402
from app.pilot import make_form                        # noqa: E402
from core.items import TEMPLATES, solve                # noqa: E402

PAGE_W, PAGE_H = 8.27, 11.69        # А4, дюйми
MARGIN = 0.75                       # поля, дюйми
CHAR_W = 0.55                       # середня ширина символу DejaVu Sans у частках кегля
OK, BAD = "✓", "✗"
PHASES = (("pre", "Вхідний тест"), ("post", "Вихідний тест"))


class PdfWriter:
    """Простий «друкар»: рядки зверху вниз, перенос слів, нова сторінка, коли місце скінчилося."""

    def __init__(self) -> None:
        self.buffer = io.BytesIO()
        self.pdf = PdfPages(self.buffer, metadata={"Title": "НМТ: мої результати"})
        self.fig = None
        self.page = 0
        self.new_page()

    def new_page(self) -> None:
        """Закриває поточну сторінку і починає нову (з номером унизу)."""
        if self.fig is not None:
            self.pdf.savefig(self.fig)
            plt.close(self.fig)
        self.fig = plt.figure(figsize=(PAGE_W, PAGE_H))
        self.page += 1
        self.fig.text(PAGE_W / 2 / PAGE_W, 0.4 / PAGE_H, str(self.page), ha="center", fontsize=9, color="#666666")
        self.y = PAGE_H - MARGIN

    def text(self, line: str, size: float = 10.5, bold: bool = False, color: str = "#191919", indent: float = 0.0,
             gap: float = 0.0) -> None:
        """Абзац з переносом слів; gap — відступ перед абзацом (дюйми)."""
        width = int((PAGE_W - 2 * MARGIN - indent) * 72 / (size * CHAR_W))
        lines = textwrap.wrap(line, width=max(width, 20)) or [""]
        step = size * 1.45 / 72
        self.y -= gap
        for part in lines:
            if self.y - step < MARGIN:
                self.new_page()
            self.y -= step
            self.fig.text((MARGIN + indent) / PAGE_W, self.y / PAGE_H, part, fontsize=size, color=color,
                          fontweight="bold" if bold else "normal", parse_math=False)

    def close(self) -> bytes:
        """Зберігає останню сторінку і повертає PDF."""
        self.pdf.savefig(self.fig)
        plt.close(self.fig)
        self.pdf.close()
        return self.buffer.getvalue()


def _question(item: dict) -> str:
    """Текст умови (з банку або з params згенерованого завдання)."""
    return item.get("question") or TEMPLATES[item["template"]][1](item["params"])


def exam_rows(rows: list, bank: list) -> list:
    """Розбір тесту з бази: [{"n", "question", "chosen", "right", "ok", "hint"}]; форму тесту відтворюємо з seed."""
    out = []
    forms = {}
    for r in sorted(rows, key=lambda r: r["slot"]):
        items = forms.setdefault(r["form"], make_form(r["form"], bank))
        item = items[r["slot"] - 1]
        out.append({"n": r["slot"], "question": _question(item), "ok": bool(r["correct"]),
                    "chosen": item["options"][r["chosen"]] if 0 <= r["chosen"] < len(item["options"]) else "—",
                    "right": item["options"][item["answer"]], "hint": item.get("explanation", "")})
    return out


def training(answers: list, bank: list) -> tuple:
    """Тренування: ({назва підтеми: [правильних, усього]}, [помилки {"question", "right", "hint"}])."""
    by_id = {it["id"]: it for it in bank}
    topics, mistakes = {}, []
    for a in answers:
        name = config.SUBTOPICS[a["subtopic"]][1]
        stat = topics.setdefault(name, [0, 0])
        stat[0] += bool(a["correct"])
        stat[1] += 1
        if not a["correct"]:
            item = by_id.get(a["item_id"]) or {"template": a["subtopic"], "params": a["params"]}
            sol = solve({"template": a["subtopic"], "params": item.get("params", a["params"])})
            mistakes.append({"question": _question(item), "right": sol["answer"], "hint": (sol["steps"] or [""])[0]})
    return topics, mistakes


def session_report(session: dict, bank: list) -> dict:
    """Одна сесія для PDF: дата, режим, бали тестів, розбір тестів, тренування."""
    tests = {phase: [t for t in session.get("test_answers", []) if t["phase"] == phase] for phase, _ in PHASES}
    topics, mistakes = training(session.get("answers", []), bank)
    return {"date": (session.get("started_at") or "")[:16].replace("T", " "),
            "arm": config.PILOT_ARM_NAMES_UA.get(session.get("arm") or "", ""),
            "tests": {phase: exam_rows(rows, bank) for phase, rows in tests.items() if rows},
            "topics": topics, "mistakes": mistakes}


def _write_test(pdf: PdfWriter, title: str, rows: list) -> None:
    """Розбір одного тесту: бал і кожне завдання з ✓/✗, для помилок — правильна відповідь і підказка."""
    right = sum(r["ok"] for r in rows)
    pdf.text(f"{title}: {right} з {len(rows)}", size=12.5, bold=True, gap=0.15)
    for r in rows:
        pdf.text(f"{r['n']}. {OK if r['ok'] else BAD}  {r['question']}", gap=0.06)
        if r["ok"]:
            pdf.text(f"Твоя відповідь: {r['chosen']} — правильно.", color="#1f7a33", indent=0.25)
        else:
            pdf.text(f"Твоя відповідь: {r['chosen']}.  Правильна: {r['right']}.", color="#b3261e", indent=0.25)
            if r["hint"]:
                pdf.text(f"Підказка: {r['hint']}", size=9.5, color="#555555", indent=0.25)


def _write_training(pdf: PdfWriter, topics: dict, mistakes: list) -> None:
    """Тренування: таблиця тем (правильних з усіх) і помилки з правильними відповідями."""
    total = sum(n for _, n in topics.values())
    right = sum(r for r, _ in topics.values())
    pdf.text(f"Тренування: {right} правильних з {total}", size=12.5, bold=True, gap=0.15)
    for name, (r, n) in sorted(topics.items(), key=lambda kv: kv[1][0] / kv[1][1]):
        pdf.text(f"• {name}: {r} з {n}", indent=0.1)
    if mistakes:
        pdf.text("Помилки в тренуванні — варто переглянути:", bold=True, gap=0.1)
        for k, m in enumerate(mistakes, 1):
            pdf.text(f"{k}. {m['question']}", gap=0.04)
            pdf.text(f"Правильна відповідь: {m['right']}", color="#1f7a33", indent=0.25)
            if m["hint"]:
                pdf.text(f"Підказка: {m['hint']}", size=9.5, color="#555555", indent=0.25)


def build_pdf(data: dict, bank: list) -> bytes:
    """PDF «Мої результати» з даних учня (storage.student_data). Порожні сесії пропускаються."""
    pdf = PdfWriter()
    pdf.text("НМТ з математики: мої результати", size=17, bold=True)
    pdf.text(f"Код учня: {data.get('code', '')}   ·   створено {datetime.now():%d.%m.%Y %H:%M}", size=9.5,
             color="#666666", gap=0.05)
    pdf.text("Файл містить лише твої відповіді. На спільному комп'ютері видали його із «Завантажень» після перегляду.",
             size=9.5, color="#666666")
    sessions = [session_report(s, bank) for s in data.get("sessions", [])]
    sessions = [s for s in sessions if s["tests"] or s["topics"]]
    if not sessions:
        pdf.text("Поки що немає відповідей.", gap=0.3)
    for k, s in enumerate(sessions, 1):
        head = f"Заняття {k} — {s['date']}" + (f" · режим: {s['arm']}" if s["arm"] else "")
        pdf.text(head, size=14, bold=True, gap=0.3)
        tests = s["tests"]
        if "pre" in tests and "post" in tests:
            pre, post = (sum(r["ok"] for r in tests[p]) for p in ("pre", "post"))
            pdf.text(f"Вхідний тест → вихідний тест: {pre} → {post} з {len(tests['post'])}", size=12, gap=0.05)
        for phase, title in PHASES:
            if phase in tests:
                _write_test(pdf, title, tests[phase])
        if s["topics"]:
            _write_training(pdf, s["topics"], s["mistakes"])
    return pdf.close()
