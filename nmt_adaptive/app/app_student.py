"""Сторінка учня: згода → код → чек-ін → завдання → розбір → рішення агента → перерва → підсумок.

Запуск (з папки nmt_adaptive):  streamlit run app/app_student.py
Streamlit перезапускає цей файл на кожен клік, тому весь стан — у st.session_state,
а логіка — у app/session.py і app/storage.py (їх тестує pytest без браузера).
"""
import random
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:          # щоб працювали import config / core / app
    sys.path.insert(0, str(ROOT))

import numpy as np          # noqa: E402
import pandas as pd         # noqa: E402
import streamlit as st      # noqa: E402

import config               # noqa: E402
from app import storage     # noqa: E402
from app import pilot_storage         # noqa: E402
from app.pilot import PilotTest, make_form   # noqa: E402
from app.session import LiveSession   # noqa: E402
from app.strategies import make_strategy     # noqa: E402
from core.pilot_design import exam_subtopics   # noqa: E402
from core.agent import QAgent         # noqa: E402
from core.item_latex import option_markdown, question_view   # noqa: E402
from core.walkthrough import walkthrough   # noqa: E402
from app.report_pdf import build_pdf   # noqa: E402
from core.items import load_bank      # noqa: E402

CONSENT_TEXT = """
**Що це.** Тренажер з математики (функції та нерівності) для підготовки до НМТ. Наступне завдання обирає
програма-агент. Це пілот наукової роботи МАН: ми перевіряємо, чи зручна платформа і чи доречні рішення агента.

**Що записуємо:** випадковий код (не ім'я), твої відповіді, час відповіді, рішення агента, а також — лише якщо
захочеш — настрій, енергію і сон за шкалою 1–5.

**Чого НЕ записуємо:** імені, прізвища, пошти, класу, дати народження, медичних даних.

**Де дані:** лише в файлі на цьому комп'ютері. В інтернет і в git вони не потрапляють.

**Твої права:** можна зупинитися будь-коли. У меню «Мої дані» можна завантажити або видалити все, що записано.
"""
PILOT_CONSENT = (f"\n**Як побудовано заняття:** тест ({len(config.PILOT_TEST_SLOTS)} завдань) → ти сам обираєш один "
                 "із трьох способів підбору завдань для тренування (усі три — корисні) → ще один такий самий тест, "
                 "щоб побачити зміни. Наприкінці можна переглянути розбір обох тестів.\n")
PILOT_KEYS = ("test", "pre_test", "post_test", "live", "arm", "card_order", "pre_score", "post_score", "pilot_order",
              "checkin")
CONSENT_BOX = ("Мені пояснили, як це працює, і мої батьки (або школа) дали згоду на участь."
               if config.REQUIRE_GUARDIAN_CONSENT else "Мені пояснили, як це працює, і я погоджуюсь.")
NO_ANSWER = "не скажу"
SCALE = [NO_ANSWER, *config.CHECKIN_SCALE]


@st.cache_resource
def get_bank() -> list:
    """Банк завдань (лише читання, спільний для всіх учнів)."""
    return load_bank()


def db() -> closing:
    """З'єднання з базою на один перезапуск сторінки: with db() as conn: ..."""
    return closing(storage.connect())


def go(step: str) -> None:
    """Перехід на інший екран."""
    st.session_state.step = step


# ----------------------------------------------------------------------------- 1. згода і 2. код
def page_consent() -> None:
    """Згода: без галочки далі не пускає і нічого не записує."""
    st.markdown(CONSENT_TEXT + (PILOT_CONSENT if config.PILOT_COMPARE else ""))
    agreed = st.checkbox(CONSENT_BOX, key="consent_box")
    if st.button("Далі", key="consent_next", disabled=not agreed, type="primary"):
        st.session_state.consent = True
        go("code")
        st.rerun()


def page_code() -> None:
    """Код учня: новий (видаємо й просимо записати) або вже наявний."""
    left, right = st.columns(2)
    with left:
        st.subheader("Я тут уперше")
        if st.button("Отримати код", key="get_code", type="primary"):
            with db() as conn:
                code = storage.new_student_code(conn, random.SystemRandom())
                storage.register_consent(conn, code, guardian_consent=config.REQUIRE_GUARDIAN_CONSENT)
            st.session_state.update(code=code, new_code=True)
            go("checkin")
            st.rerun()
    with right:
        st.subheader("Я вже маю код")
        typed = st.text_input("Твій код", key="code_input", max_chars=config.STUDENT_CODE_LENGTH)
        if st.button("Увійти", key="login"):
            login(typed.strip().upper())


def login(code: str) -> None:
    """Вхід за кодом: код має бути в базі; згоду оновлюємо (галочку щойно поставили знову)."""
    with db() as conn:
        if not storage.student_exists(conn, code):
            st.error("Такого коду немає. Перевір літери або отримай новий код.")
            return
        storage.register_consent(conn, code, guardian_consent=config.REQUIRE_GUARDIAN_CONSENT)
    st.session_state.update(code=code, new_code=False)
    go("checkin")
    st.rerun()


# ----------------------------------------------------------------------------- 3. чек-ін
def page_checkin() -> None:
    """Добровільний чек-ін 1–5. «Пропустити» — агент працює із середньою самооцінкою."""
    if st.session_state.get("new_code"):
        st.success(f"Твій код: **{st.session_state.code}** — запиши його, щоб наступного разу продовжити.")
    st.write("Як ти зараз? (1 — погано, 5 — чудово). Це необов'язково.")
    answers = {key: st.select_slider(label, SCALE, value=NO_ANSWER, key=f"checkin_{key}")
               for key, label in config.CHECKIN_QUESTIONS.items()}
    start, skip = st.columns(2)
    if start.button("Почати", key="checkin_start", type="primary"):
        start_session({k: (None if v == NO_ANSWER else v) for k, v in answers.items()})
    if skip.button("Пропустити", key="checkin_skip"):
        start_session({})


def start_session(checkin: dict) -> None:
    """Нова сесія: запис у базу; у режимі порівняння — вхідний тест, інакше — одразу тренування з Q-агентом."""
    for key in PILOT_KEYS:
        st.session_state.pop(key, None)
    with db() as conn:
        st.session_state.session_id = storage.start_session(conn, st.session_state.code, checkin)
    st.session_state.update(closed=False, new_code=False, checkin=checkin)
    if config.PILOT_COMPARE:
        begin_exam("pre")
        return
    agent = QAgent.load(config.POLICY_PATH, np.random.default_rng(0))   # ε = 0, без навчання
    st.session_state.live = LiveSession(agent, get_bank(), checkin, seed=new_seed())
    next_step()


def new_seed() -> int:
    """Випадковість середовища для нової сесії."""
    return random.SystemRandom().randrange(config.SESSION_SEED_MAX)


# ----------------------------------------------------------------------------- режим порівняння: тести і вибір
def begin_exam(phase: str) -> None:
    """Вхідний ("pre") або вихідний ("post") тест: форма — за порядком учня (AB / BA)."""
    with db() as conn:
        order = pilot_storage.form_order(conn, st.session_state.code, random.SystemRandom())
        pilot_storage.set_phase(conn, st.session_state.session_id, phase)
    form = order[0] if phase == "pre" else order[1]
    test = PilotTest(phase, form, make_form(form, get_bank()))
    st.session_state.update(pilot_order=order, test=test, **{f"{phase}_test": test})   # для розбору в підсумку
    go("exam")
    st.rerun()


def show_question(item: dict) -> None:
    """Умова як у підручнику: текст, а формула — окремим рядком математичним набором (system, дроби, корені)."""
    view = question_view(item)
    st.markdown(f"#### {view['lead']}")
    st.latex(view["formula"])
    if view["tail"]:
        st.markdown(f"#### {view['tail']}")


def option_labels(item: dict) -> list:
    """Варіанти «А) …» з формулами (проміжки, дроби, ∞ — математичним набором)."""
    return [f"{'АБВГ'[i]}) {option_markdown(text)}" for i, text in enumerate(item["options"])]


def show_walkthrough(steps: list) -> None:
    """Покроковий розв'язок: «Крок N. Назва» + пояснення, формули окремими рядками, малюнок."""
    for s in steps:
        st.markdown(f"**{s['title']}.** {s['text']}" if s["text"] else f"**{s['title']}**")
        for line in s["math"]:
            st.latex(line)
        if s["figure"]:
            st.image(s["figure"])


def page_exam() -> None:
    """Тест без розбору (PILOT_TEST_SLOTS завдань); бал і розбір помилок — у підсумку."""
    test = st.session_state.test
    intro = ("Спершу короткий тест — щоб побачити, з чого починаємо." if test.phase == "pre"
             else "Останній крок — ще один короткий тест, щоб побачити, що змінилось.")
    st.info(f"**{'Вхідний' if test.phase == 'pre' else 'Вихідний'} тест.** {intro} "
            "Розбору тут не буде — відповідай, як знаєш; усі помилки розберемо в кінці.", icon="📝")
    item, k = test.current, len(test.results)
    st.caption(f"Завдання {k + 1} з {len(test.items)} · {item['subtopic_name']}")
    show_question(item)
    labels = option_labels(item)
    choice = st.radio("Обери відповідь:", range(len(labels)), format_func=labels.__getitem__, index=None,
                      key=f"exam_{test.phase}_{k}")
    if st.button("Відповісти", key="exam_btn", disabled=choice is None, type="primary"):
        exam_answer(test, choice)
    stop_button()


def exam_answer(test: PilotTest, choice: int) -> None:
    """Записує відповідь тесту; після останньої — бал і наступний крок (вибір режиму або підсумок)."""
    record = test.answer(choice)
    try:
        with db() as conn:
            pilot_storage.save_test_answer(conn, st.session_state.session_id, record)
            if test.done:
                pilot_storage.save_score(conn, st.session_state.session_id, test.phase, test.score)
    except sqlite3.Error:
        st.session_state.save_error = True
    if not test.done:
        st.rerun()
    st.session_state[f"{test.phase}_score"] = test.score
    if test.phase == "post":
        with db() as conn:
            pilot_storage.set_phase(conn, st.session_state.session_id, "done")
        finish(dropped=False)
    else:
        after_pre_test()


def after_pre_test() -> None:
    """Після вхідного тесту: учень обирає режим (або програма розподіляє порівну)."""
    if config.PILOT_ASSIGNMENT == "random":
        with db() as conn:
            arm = pilot_storage.assign_arm(conn, random.SystemRandom())
        pick_arm(arm, None)
    with db() as conn:
        pilot_storage.set_phase(conn, st.session_state.session_id, "choose")
    go("choose")
    st.rerun()


def page_pre_post_break() -> None:
    """Однакова для всіх коротка перерва перед вихідним тестом (щоб утома менше впливала на результат)."""
    st.subheader(f"☕ Коротка перерва перед вихідним тестом — {config.BREAK_MINUTES} хв")
    st.write("Встань, розімнися, попий води. Тренування завершено, лишився останній тест — "
             "без підказок, а розбір помилок побачиш у кінці.")
    if st.button("Почати вихідний тест", key="start_post", type="primary"):
        begin_exam("post")
    stop_button()


def page_choose() -> None:
    """Вибір режиму тренування: три картки у випадковому порядку, нейтральні описи."""
    if "card_order" not in st.session_state:
        order = list(config.PILOT_ARMS)
        random.SystemRandom().shuffle(order)
        st.session_state.card_order = order
    st.subheader("Обери, як тренуватися")
    st.write(f"Далі — {config.PILOT_TRAIN_ITEMS} завдань з розбором після кожної відповіді. Усі три способи корисні.")
    for position, arm in enumerate(st.session_state.card_order, 1):
        title, text = config.PILOT_ARM_CARDS_UA[arm]
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(text)
            if st.button("Обрати", key=f"choose_{arm}"):
                pick_arm(arm, position)
    stop_button()


def pick_arm(arm: str, position: int | None) -> None:
    """Записує режим і починає тренування: стартова θ̂ — з вхідного тесту; тестові завдання не повторюються."""
    with db() as conn:
        pilot_storage.choose_arm(conn, st.session_state.session_id, arm, position)
    bank = get_bank()
    tests = make_form("A", bank) + make_form("B", bank)
    st.session_state.arm = arm
    cover = exam_subtopics() if config.PILOT_COVER_TESTED else None     # етап 12: теми тесту — обов'язкові
    st.session_state.live = LiveSession(make_strategy(arm, bank, tests), bank, st.session_state.checkin, new_seed(),
                                        session_items=config.PILOT_TRAIN_ITEMS, warm=st.session_state.test.results,
                                        exclude=tests, must_cover=cover)
    next_step()


def next_step() -> None:
    """Агент обирає дію: завдання (секундомір стартує) або перерву (рішення про перерву теж записуємо)."""
    decision = st.session_state.live.decide()
    if decision["action"] == "short_break":
        with db() as conn:
            st.session_state.break_id = storage.save_break(conn, st.session_state.session_id, decision)
    go("break" if decision["action"] == "short_break" else "task")
    st.rerun()


# ----------------------------------------------------------------------------- 4–6. завдання, розбір, рішення агента
def show_decision() -> None:
    """Рішення агента: що далі (жирним), чому (факти) і, за бажанням, стан, з якого він обирав."""
    decision = st.session_state.live.decision
    if decision["state_view"] is None:          # CAT, «звичайний тест», обов'язкова тема: тема, складність, причина
        st.info(decision["text"] + (f"\n\n{decision['reason']}" if decision["reason"] else ""), icon="📘")
        return
    st.info(f"**{decision['text']}**\n\n{decision['reason']}", icon="🤖")
    with st.expander("Як агент це вирішив?"):
        if decision["fallback"]:
            st.write("Такої ситуації агент у навчанні не бачив, тому діє просте запасне правило. Він бачив:")
        else:
            st.write("Агент бачить 4 речі і для кожної ситуації має вивчену найкращу дію "
                     f"(навчався на {config.TRAIN_EPISODES:,} сесіях з віртуальними учнями):".replace(",", " "))
        st.markdown("\n".join(f"- {label}: **{value}**" for label, value in decision["state_view"]))


def page_task() -> None:
    """Завдання з 4 варіантами. Час іде від показу завдання до натискання «Відповісти»."""
    live = st.session_state.live
    item = live.item
    show_decision()
    st.caption(f"Завдання {live.env.items_done + 1} з {live.env.session_items} · {item['subtopic_name']}")
    show_question(item)
    labels = option_labels(item)
    choice = st.radio("Обери відповідь:", range(len(labels)), format_func=labels.__getitem__, index=None,
                      key=f"answer_{live.env.items_done}")
    if st.button("Відповісти", key="answer_btn", disabled=choice is None, type="primary"):
        out = live.answer(choice)
        save_answer(out["record"])
        if live.done and not config.PILOT_COMPARE:   # останнє завдання: сесію закриваємо одразу
            close_session(dropped=False)
        st.session_state.feedback = out["feedback"]
        go("feedback")
        st.rerun()
    stop_button()


def save_answer(record: dict) -> None:
    """Запис відповіді; якщо база зайнята чи недоступна — повідомлення, але сесія не ламається."""
    try:
        with db() as conn:
            storage.save_answer(conn, st.session_state.session_id, record)
    except sqlite3.Error:
        st.session_state.save_error = True


def page_feedback() -> None:
    """Розбір після відповіді: правильно — один рядок; помилка — кроки і типова помилка."""
    fb = st.session_state.feedback
    if st.session_state.pop("save_error", False):
        st.error("Цю відповідь не вдалося записати (база зайнята). Можна продовжувати.")
    if fb["correct"]:
        st.success(f"✅ Правильно! Відповідь: **{option_markdown(fb['answer'])}**")
        with st.expander("Подивитися розв'язок крок за кроком"):
            show_walkthrough(fb["walkthrough"])
    else:
        st.error(f"❌ Помилка. Твоя відповідь: {option_markdown(fb['chosen'])}. "
                 f"Правильна: **{option_markdown(fb['answer'])}**")
        st.markdown("### Розв'язок крок за кроком")
        with st.container(border=True):
            show_walkthrough(fb["walkthrough"])
        st.warning(f"Типова помилка: {fb['typical_error']}")
    if st.session_state.live.done and config.PILOT_COMPARE:
        if st.button("До вихідного тесту", key="to_post", type="primary"):
            if config.PILOT_BREAK_BEFORE_POST:
                go("pre_post_break")
                st.rerun()
            begin_exam("post")
        stop_button()
    elif st.session_state.live.done:
        if st.button("Підсумок", key="to_summary", type="primary"):
            finish(dropped=False)
    else:
        if st.button("Далі", key="feedback_next", type="primary"):
            next_step()
        stop_button()


def page_break() -> None:
    """Перерва, яку запропонував агент. Повернутися можна раніше."""
    show_decision()
    st.subheader(f"☕ Перерва {config.BREAK_MINUTES} хвилини")
    st.write("Встань, розімнися, попий води. Коли будеш готовий — натисни «Продовжити».")
    energy = st.select_slider("Як енергія зараз? (необов'язково)", SCALE, value=NO_ANSWER, key="break_energy")
    if st.button("Продовжити", key="break_continue", type="primary"):
        report = None if energy == NO_ANSWER else energy
        st.session_state.live.take_break(report)
        with db() as conn:
            storage.break_taken(conn, st.session_state.break_id, report)
        next_step()
    stop_button()


def stop_button() -> None:
    """Учень може зупинитися будь-коли (сесія рахується достроково завершеною)."""
    if st.button("Завершити зараз", key="stop"):
        finish(dropped=True)


def close_session(dropped: bool) -> None:
    """Записує кінець сесії в базу (лише один раз)."""
    if st.session_state.get("closed"):
        return
    live = st.session_state.get("live")
    with db() as conn:
        storage.end_session(conn, st.session_state.session_id, dropped, live.stats() if live else {})
    st.session_state.closed = True


def finish(dropped: bool) -> None:
    """Кінець сесії: запис у базу (якщо ще не записано) і підсумок."""
    close_session(dropped)
    go("summary")
    st.rerun()


# ----------------------------------------------------------------------------- 8. підсумок
def page_summary() -> None:
    """Підсумок сесії: тести «вхід → вихід» (режим порівняння), тренування, прогрес за днями."""
    st.subheader("Підсумок")
    show_exam_scores()
    results_pdf_button()       # одразу під балами, щоб не шукати під довгим розбором
    show_exam_review()
    live = st.session_state.get("live")
    if live is not None and live.results:
        s = live.summary()
        st.metric("Тренування: правильних відповідей", f"{s['right']} з {s['items']}")
        if s["good"]:
            st.success("Вдалося: " + ", ".join(s["names"][t] for t in s["good"]))
        if s["weak"]:
            st.warning("Варто повторити: " + ", ".join(s["names"][t] for t in s["weak"]))
    with db() as conn:
        history = storage.student_history(conn, st.session_state.code)
    if len(history) > 1:      # прогрес має сенс між днями (дні без відповідей не показуємо)
        st.write("Частка правильних відповідей за днями:")
        st.line_chart(pd.DataFrame({"частка правильних": [h["accuracy"] for h in history]},
                                   index=[h["day"] for h in history]))
    again, leave = st.columns(2)
    if again.button("Нова сесія", key="again", type="primary"):
        go("checkin")
        st.rerun()
    if leave.button("Вийти (наступний учень)", key="logout_summary"):
        logout()


# ----------------------------------------------------------------------------- 9. мої дані
def results_pdf_button() -> None:
    """Кнопка «Завантажити мої результати (PDF)»: тести з розбором, тренування, помилки. PDF перебудовується
    лише тоді, коли в базі з'явилися нові відповіді (інакше — з пам'яті сесії)."""
    code = st.session_state.code
    with db() as conn:
        data = storage.student_data(conn, code)
    stamp = (code, sum(len(s["answers"]) + len(s["test_answers"]) for s in data.get("sessions", [])))
    if st.session_state.get("pdf_stamp") != stamp:
        st.session_state.update(pdf_stamp=stamp, pdf_bytes=build_pdf(data, get_bank()))
    st.download_button("📄 Завантажити мої результати (PDF)", st.session_state.pdf_bytes,
                       file_name=f"nmt_результати_{code}.pdf", mime="application/pdf", key="results_pdf")
    st.caption("На спільному комп'ютері видали файл із «Завантажень» після перегляду.")


def show_exam_review() -> None:
    """Розбір вхідного і вихідного тестів: кожне завдання, твоя і правильна відповідь, для помилок — розв'язок."""
    tests = [("Вхідний тест", st.session_state.get("pre_test")), ("Вихідний тест", st.session_state.get("post_test"))]
    tests = [(name, t) for name, t in tests if t is not None and t.results]
    if not tests:
        return
    st.markdown("### Розбір тестів")
    for tab, (name, test) in zip(st.tabs([f"{n}: {t.score} з {len(t.results)}" for n, t in tests]), tests):
        with tab:
            for k, (item, chosen, ok) in enumerate(test.review(), 1):
                show_review_item(k, item, chosen, ok)


def show_review_item(k: int, item: dict, chosen: int, ok: bool) -> None:
    """Одне завдання тесту в розборі: умова, відповіді, ✓/✗; розв'язок — розгорнутий для помилок."""
    with st.container(border=True):
        st.markdown(f"**{k}. {'✅' if ok else '❌'}** {item['subtopic_name']}")
        show_question(item)
        right = option_markdown(item["options"][item["answer"]])
        if ok:
            st.success(f"Твоя відповідь правильна: **{right}**")
        else:
            st.error(f"Твоя відповідь: {option_markdown(item['options'][chosen])}. Правильна: **{right}**")
        with st.expander("Розв'язок крок за кроком", expanded=not ok):
            show_walkthrough(walkthrough(item)["steps"])


def show_exam_scores() -> None:
    """«Вхідний тест: 3 з 12 → вихідний: 5 з 12» (якщо тести були)."""
    pre, post = st.session_state.get("pre_score"), st.session_state.get("post_score")
    if pre is None:
        return
    total = len(config.PILOT_TEST_SLOTS)
    if post is None:
        st.metric("Вхідний тест", f"{pre} з {total}")
        return
    st.metric("Вхідний тест → вихідний тест", f"{pre} → {post} з {total}", delta=post - pre)


def sidebar_my_data() -> None:
    """Меню «Мої дані»: код, вихід і видалення з підтвердженням (PDF з результатами — у підсумку)."""
    code = st.session_state.get("code")
    if not code:
        return
    st.sidebar.header("Мої дані")
    shown = code if st.sidebar.toggle("Показати мій код", key="show_code") else "•" * len(code)
    st.sidebar.write(f"Код: **{shown}**")
    if st.sidebar.button("Вийти (наступний учень)", key="logout"):
        logout()
    sure = st.sidebar.checkbox("Так, видалити все назавжди", key="delete_sure")
    if st.sidebar.button("Видалити мої дані", key="delete", disabled=not sure):
        with db() as conn:
            storage.delete_student(conn, code)
        st.session_state.clear()
        st.session_state.deleted = True
        st.rerun()


def logout() -> None:
    """Вихід: незавершена сесія закривається як дострокова, стан сторінки очищується (для спільного ПК)."""
    if st.session_state.get("session_id") is not None and not st.session_state.get("closed"):
        close_session(dropped=True)
    st.session_state.clear()
    st.rerun()


SCREENS = {"consent": page_consent, "code": page_code, "checkin": page_checkin, "exam": page_exam,
           "choose": page_choose, "pre_post_break": page_pre_post_break, "task": page_task,
           "feedback": page_feedback, "break": page_break, "summary": page_summary}


def main() -> None:
    """Точка входу сторінки учня."""
    st.set_page_config(page_title="Тренажер НМТ", page_icon="📐")
    st.title("📐 Тренажер НМТ: функції та нерівності")
    st.session_state.setdefault("step", "consent")
    if st.session_state.pop("deleted", False):
        st.success("Усі твої дані видалено.")
    sidebar_my_data()
    SCREENS[st.session_state.step]()


main()
