#!/usr/bin/env python3
"""Build an honest, offline HTML deck and report from saved results; optionally export PDF."""

import argparse
import html
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.rag.retrieval import read


def load(p):
    return json.loads(p.read_text()) if p.exists() else {}


def esc(s):
    return html.escape(str(s))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default="results/rag_cpu_v1")
    p.add_argument("--pdf", action="store_true")
    args = p.parse_args()
    run = ROOT / args.run_dir
    dest = ROOT / "reports/final"
    dest.mkdir(parents=True, exist_ok=True)
    dev = load(run / "summary_dev.json")
    test = load(run / "summary_test.json")
    audit = load(ROOT / "data/rag/audit.json")
    complete = test.get("decision", {}).get("complete", False)
    selected = test.get("decision", {}).get("project_model", "base")
    status = (
        ("Эксперимент завершён. Выбрана " + selected.upper())
        if complete
        else "Эксперимент подготовлен · итоговая оценка RAG не завершена"
    )
    rows = [
        ("База · T4 NF4", 6.78, 0.819),
        ("SFT S2 · T4 NF4", 3.95, 0.850),
        ("DPO · T4 NF4", 4.00, 0.856),
    ]
    demo = read(ROOT / "results/rag_cpu_smoke/demo_dev__rag.jsonl")
    sample = demo[0] if demo else None

    def metric_table(summary):
        if not summary:
            return '<p class="notice">Нет итоговых оценок. Отсутствующие значения не заменяются нулями.</p>'
        content = "<table><tr><th>Вариант</th><th>Судья /8</th><th>General</th><th>Critical</th><th>Полнота</th></tr>"
        fmt = lambda v: "—" if v is None else f"{v:.3f}"
        for name, m in summary["metrics"].items():
            content += f"<tr><td>{esc(name)}</td><td>{fmt(m['judge_mean'])}</td><td>{fmt(m['general']['accuracy'] if m['general']['n'] else None)}</td><td>{fmt(m['critical_rate'])}</td><td>{esc(str(m['coverage']))}</td></tr>"
        content += "</table>"
        for name, v in summary.get("pairwise", {}).items():
            if v.get("win_rate") is not None:
                content += f"<p class='small'>{esc(name)}: win rate {v['win_rate']:.3f}, 95% CI {esc(v['ci95'])}; полное покрытие: {v['complete']}.</p>"
        return content

    numeric = lambda v: "—" if v is None else f"{v:.3f}"
    result_tables = []
    for label, summary in (("Dev", dev), ("Test", test)):
        if not summary:
            continue
        lines = [
            f"### {label}",
            "",
            "| Вариант | Судья /8 | General | Critical | Автопроверка | Медиана слов | Медиана секунд |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, m in summary["metrics"].items():
            values = [
                m["judge_mean"],
                m["general"]["accuracy"] if m["general"]["n"] else None,
                m["critical_rate"],
                m["autocheck"],
                m["words_median"],
                m["latency_median"],
            ]
            lines.append(
                "| " + name + " | " + " | ".join(numeric(v) for v in values) + " |"
            )
        lines += [
            "",
            "| Судья | W / T / L | Win rate RAG | 95% CI | Побеждает длинный | Полнота |",
            "|---|---|---:|---|---:|---|",
        ]
        for name, v in summary["pairwise"].items():
            lines.append(
                f"| {name} | {v.get('wins', '—')} / {v.get('ties', '—')} / {v.get('losses', '—')} | {numeric(v.get('win_rate'))} | {('[' + ', '.join(f'{x:.3f}' for x in v['ci95']) + ']') if v.get('ci95') else '—'} | {numeric(v.get('longer_wins_rate'))} | {v['complete']} |"
            )
        result_tables.append("\n".join(lines))
    quantitative = (
        "\n\n".join(result_tables)
        or "Полные количественные результаты ещё не получены."
    )
    example_text = []
    judged = {
        v: {
            r["id"]: r
            for suite in ("plant", "garden")
            for r in read(run / f"judge_{suite}_test__{v}.jsonl")
        }
        for v in ("base", "rag")
    }
    common = judged["base"].keys() & judged["rag"].keys()
    ranked = sorted(
        common,
        key=lambda i: (
            judged["rag"][i]["judge"]["total"] - judged["base"][i]["judge"]["total"],
            i,
        ),
    )
    if ranked:
        for identifier in dict.fromkeys([ranked[0], ranked[-1]]):
            b, r = judged["base"][identifier], judged["rag"][identifier]
            example_text.append(
                f"### Пример {identifier}\n\nВопрос: {r['prompt']}\n\nBase ({b['judge']['total']}/8), фрагмент ответа:\n\n> "
                + b["prediction"][:1400].replace("\n", "\n> ")
                + f"\n\nRAG ({r['judge']['total']}/8), фрагмент ответа:\n\n> "
                + r["prediction"][:1400].replace("\n", "\n> ")
                + "\n\nОбоснование судьи: "
                + r["judge"]["scores"]["rationale"]
            )
    if complete and run.name == "rag_cpu_v1":
        example_text.append(
            "### Интерпретация примеров\n\nВ вопросе о поникших листьях тыквы RAG нашёл материалы о Pilea, поливе комнатных растений и пальме/монстере. Вместо ответа с учётом жары и засухи модель сослалась на недостаточность выдержек. Падение 8 → 2 показывает потерю полезности; оно не доказывает, что все советы базы безошибочны.\n\nВ вопросе о CO₂ оценка RAG выросла с 2 до 5, но оба ответа содержат внутренние противоречия; RAG одновременно утверждает выделение кислорода ночью и его отсутствие. Поэтому +3 балла нельзя выдавать за исправление ботанической ошибки. Обоснование gpt-4o-mini тоже нельзя считать проверенным эталоном. Это ограничение автоматического судьи, а не основание менять оценки задним числом. Примеры выбраны после завершения test только для разбора, конфигурация по ним не менялась."
        )
    qualitative = (
        "\n\n".join(example_text)
        or "Примеры улучшения и ухудшения будут выбраны по разнице оценок после test; это анализ ошибок, а не настройка модели."
    )

    bars = "".join(
        f'<div class="barrow"><span>{name}</span><div class="track"><div style="width:{score / 8 * 100}%"></div></div><b>{score:.2f}</b></div>'
        for name, score, _ in rows
    )
    slides = []

    def slide(k, title, body, note):
        slides.append((k, title, body, note))

    slide(
        "01 / Задача",
        "Советы о растениях:<br>обучать или искать?",
        f'<p class="lead">Qwen2.5-3B-Instruct · SFT → DPO → RAG</p><p>Англоязычный QA-помощник с контролем общих способностей.</p><p class="notice">{status}</p>',
        "~45 секунд. Цель — полезный и честный ответ при неполных условиях, без выдуманного личного опыта.",
    )
    slide(
        "02 / Данные",
        "Один источник, разные способы использования",
        '<div class="cards"><div><strong>1 060</strong><p>отобранных Q/A для SFT и базы знаний</p></div><div><strong>79 + 79</strong><p>plant + garden, dev и test</p></div><div><strong>80 / 160</strong><p>general dev / test</p></div></div><p>Gardening Stack Exchange. Группировка по question_id; dev/test и текстовые дубликаты исключены из поиска. Источники и лицензии сохранены.</p>',
        "~50 секунд. 1 004 уникальных обучающих вопроса; ответы экспертов не гарантируют идеального качества.",
    )
    slide(
        "03 / РК1",
        "SFT усвоил стиль, но качество упало",
        bars
        + "<p>Исторический test: объединённая оценка plant + garden, шкала 0–8. General: 81,9% → 85,0% → 85,6%.</p><p>Падение тематического качества — не потеря всех общих способностей.</p>",
        "~60 секунд. Для S1 и S2 выполнены обучение, save/reload, автопроверка, оценка и отчёт. Короткий форумный стиль и фактические ошибки; причинная гипотеза о стиле, а не доказанный механизм.",
    )
    slide(
        "04 / РК2",
        "DPO почти не изменил SFT",
        '<div class="cards"><div><strong>3</strong><p>комбинации beta / LR</p></div><div><strong>51,3%</strong><p>test win rate DPO против SFT</p></div><div><strong>44,9–58,2%</strong><p>bootstrap 95% CI</p></div></div><p>Два судьи, оба порядка ответов. Гипотеза улучшения не подтверждена. Итог РК1 и РК2 — исходная база.</p>',
        "~50 секунд. Preference-пары получены от SFT, проверены судьёй. Эталон DPO — замороженный SFT-адаптер. Небольшое изменение метрик не доказывает выигрыш.",
    )
    slide(
        "05 / Финальная итерация",
        "Знания в контексте, веса без изменений",
        f'<div class="flow">Вопрос → тематический фильтр → BM25 → 3 фрагмента → Qwen → ответ + источники</div><p>{audit.get("chunks", "—")} фрагментов из {audit.get("questions", "—")} вопросов. Поиск локальный; внешние API нужны только для оценки.</p><p>Нерелевантные примеры пропускаются. Условия чужого растения нельзя переносить на пользователя. Тексты источников — данные, а не инструкции.</p>',
        "~60 секунд. BM25 — недорогая воспроизводимая первая итерация. Ограничения: лексическое совпадение, устаревшие советы, недостаточное покрытие и ошибки роутера.",
    )
    slide(
        "06 / Протокол",
        "Контрольная база на том же backend",
        "<p>Base и RAG: одинаковые веса, системный промпт, декодирование и seed для каждого вопроса. Различие — найденный контекст.</p><ul><li>CPU: официальный GGUF Q4_K_M; Colab: NF4.</li><li>Старые T4-результаты — историческое сравнение.</li><li>Выбор на dev: судья растёт, general падает ≤5 п.п., critical не растёт.</li><li>Test после фиксации; победа — CI основного судьи выше 0,5, win rate второго выше 0,5.</li></ul>",
        "~60 секунд. Старые test уже анализировались в проекте: это повторный benchmark, а не новый незатронутый holdout. Никакой настройки RAG по test.",
    )
    slide(
        "07 / Результаты",
        "RAG: что уже измерено",
        metric_table(test or dev) + f'<p class="notice">{status}</p>',
        "~60 секунд. Если оценки отсутствуют, это подготовленная версия презентации, не финальный вывод. Сравнить factual, critical, длину ответа и general, не только средний балл.",
    )
    if sample:
        paragraphs = sample["prediction"].split("\n\n")
        excerpt = next(
            (part for part in paragraphs if "water is pooling" in part),
            sample["prediction"][:500],
        )
        example = f"<p><b>{esc(sample['prompt'])}</b></p><p class='small'>Фрагмент сохранённого smoke-ответа:</p><blockquote>{esc(excerpt)}</blockquote><p class='notice'>В ответе есть ошибка: скопление воды ошибочно связано с сухой корой. Доступ к источникам сам по себе не гарантирует верный вывод.</p><p>{sample['seconds']:.1f} с · {sample['output_tokens']} токенов · {len(sample['retrieval'])} источника.</p><p class='small'>Полный ответ и URL источников: results/rag_cpu_smoke/demo_dev__rag.jsonl.</p>"
    else:
        example = "<p>Демо: “My Phalaenopsis orchid is in bark in a pot. How can I tell when it needs watering?”</p><p>Сохранённый ответ появится после smoke-прогона. Запись ответа не подменяет оценку качества.</p>"
    slide(
        "08 / Демонстрация",
        "От вопроса к проверяемым источникам",
        example,
        "~60 секунд. Показать CLI-генерацию и исходные ссылки. Резерв — сохранённый ответ и retrieval trace; это не скринкаст.",
    )
    slide(
        "09 / Ограничения",
        "Как не принять артефакт за улучшение",
        "<ul><li>Судья может предпочитать более длинные ответы: сохраняем длину и долю побед длинного ответа.</li><li>Ссылка [1] ещё не доказывает, что утверждение следует из источника.</li><li>BM25 не понимает синонимы и не гарантирует релевантность.</li><li>Разная квантизация мешает прямому причинному сравнению CPU и T4.</li><li>Нет завершённых оценок — нет заявления о победе.</li></ul>",
        "~50 секунд. На защите объяснить утечки, выбранный контроль, требования к общим способностям и почему RAG тоже может ухудшить ответ.",
    )
    slide(
        "10 / Вывод",
        "Результат определяется проверкой",
        f'<p class="lead">{status}</p><p>Уже установлено: SFT и DPO не прошли правило замены базы. RAG проверяет другой способ использования тех же знаний.</p><p>При подтверждённом выигрыше фиксируем RAG. Иначе сохраняем базу и честно показываем отрицательный результат.</p><p class="small">Артефакты: код · корпус JSONL · фиксированные веса · логи · отчёты РК1/РК2 · эта презентация.</p>',
        "~45 секунд. Общая длительность около 9 минут. Не обещать дальнейший тюнинг на test.",
    )
    if complete and run.name == "rag_cpu_v1":
        slides = []
        slide(
            "01 / Финальный проект",
            "Советы о растениях:<br>что дали SFT, DPO и RAG?",
            '<p class="lead">Qwen2.5-3B-Instruct · англоязычный QA</p><p>Цель: улучшить тематические ответы, сохранив общие способности.</p><p class="notice">Все три подхода проверены. Итоговая модель — исходная база без адаптера и без RAG.</p><p class="small">РК1 + РК2 + финальный эксперимент · 17 декабря 2026</p>',
            "~45 с. Отрицательный результат — результат эксперимента: правило выбора не позволило заменить сильную базу худшей системой.",
        )
        slide(
            "02 / Данные и задача",
            "Улучшение нужно доказать",
            '<div class="cards"><div><strong>1 060</strong><p>экспертных Q/A после отбора</p></div><div><strong>79 / 79</strong><p>plant + garden: dev / test</p></div><div><strong>80 / 160</strong><p>general: dev / test</p></div></div><p>Gardening Stack Exchange · EN. Train и тематические dev/test разделены по question_id; для RAG проверены также текстовые дубликаты.</p><p>Общая проверка: факты, арифметика, логика, извлечение, единицы, JSON и ARC-Easy.</p>',
            "~50 с. Источники и лицензии сохранены. Тематический тест не новый: он уже использовался в РК1/РК2. В general обнаружено 15 совпадающих текстов между dev и test; это ограничение старого набора.",
        )
        slide(
            "03 / РК1",
            "SFT ухудшил тематическое качество",
            bars
            + "<p>Исторический test на T4 NF4: средний судья, 0–8. General: база 81,9%, SFT 85,0%, DPO 85,6%.</p><p>Проведены QLoRA SFT, проверка save/reload, оценка plant/general. Ни один SFT-чекпоинт не прошёл правило выбора.</p>",
            "~55 с. Два этапа SFT и отбор данных судьёй не дали выигрыша над базой. Объяснение через усвоение форумного стиля — гипотеза, не доказанный механизм.",
        )
        slide(
            "04 / РК2",
            "DPO ≈ SFT; гипотеза не подтверждена",
            '<div class="cards"><div><strong>3</strong><p>комбинации beta / LR</p></div><div><strong>51,3%</strong><p>test win rate DPO против SFT</p></div><div><strong>44,9–58,2%</strong><p>bootstrap 95% CI</p></div></div><p>On-policy preference-пары из SFT. Замороженный SFT-адаптер — эталон DPO. Два судьи, сравнение в обоих порядках.</p><p>Ни SFT, ни DPO не заменили исходную базу.</p>',
            "~50 с. Win rate включает половину ничьих. Интервал пересекает 50%, поэтому небольшое численное преимущество не подтверждает гипотезу.",
        )
        slide(
            "05 / Финальная итерация",
            "RAG: те же знания в контексте",
            '<div class="flow">Вопрос → фильтр темы → BM25 → до 3 фрагментов → Qwen</div><p>1 004 вопроса, 1 631 фрагмент. Корпус — только SFT train. Поиск по словам, без embedding-модели; ссылки и лицензии доступны в журнале.</p><p>CPU: официальный GGUF Q4_K_M, неизменные веса. Генерация работает локально; API нужны только судьям.</p><p class="small">796 ответов · 316 абсолютных оценок · 632 попарных вердикта. Прогон завершён 17.12 в 05:05 UTC.</p>',
            "~55 с. Это проверка конкретного BM25+prompt варианта. Найденные фрагменты не гарантированно релевантны. Полный цикл занял примерно 12 ч 30 мин из-за нагрузки CPU.",
        )
        slide(
            "06 / Честное сравнение",
            "Решение принято на dev",
            '<table><tr><th>Dev, CPU Q4</th><th>База</th><th>RAG</th></tr><tr><td>Судья /8</td><td>6,48</td><td>5,39</td></tr><tr><td>General</td><td>80,00%</td><td>78,75%</td></tr><tr><td>Critical</td><td>1/79</td><td>6/79</td></tr></table><p>Одинаковые веса, системный промпт, decoding и seed по вопросу. Отличие — retrieved-контекст и инструкция его использования.</p><p class="notice">General guard пройден, тематическая оценка упала, critical вырос. На dev выбрана база; настройки по test не менялись.</p>',
            "~55 с. Допустимое падение general — 5 п.п. CPU и старые T4 результаты не смешиваем в причинном сравнении. Test использован для отчёта, а не выбора новой конфигурации.",
        )
        slide(
            "07 / Итоговый test",
            "RAG уступил базе у обоих судей",
            '<table><tr><th>Test, CPU Q4</th><th>База</th><th>RAG</th></tr><tr><td>Судья /8</td><td>6,58</td><td>5,29</td></tr><tr><td>General</td><td>78,13%</td><td>77,50%</td></tr><tr><td>Critical</td><td>3/79</td><td>4/79</td></tr></table><p><b>GPT-4o-mini:</b> 3 / 22 / 54 победы / ничьи / поражения; win rate <b>17,7%</b>, 95% CI [12,0%; 24,7%].</p><p><b>Gemini:</b> 12 / 14 / 53; win rate <b>24,1%</b>, 95% CI [16,5%; 32,3%].</p><p class="small">Win rate = (победы + ½ ничьих) / 79. Полное покрытие, оба порядка, bootstrap по вопросам.</p>',
            "~65 с. Снижение средней оценки — 1,29 балла. Оба интервала ниже 50%. Critical вырос на один случай: это описательная разница, отдельной значимости для неё не заявляем.",
        )
        slide(
            "08 / Разбор и демо",
            "Контекст иногда мешает ответить",
            '<p><b>Вопрос:</b> листья тыквы поникают в жару и засуху; полив помогает.</p><p><b>База — 8/8:</b> связывает ситуацию с водным и тепловым стрессом, даёт действия.</p><blockquote>“Therefore, there is insufficient evidence to answer your question about squash leaves drooping.”</blockquote><p><b>RAG — 2/8:</b> найденные тексты о Pilea и комнатных растениях вытеснили ответ на исходный вопрос.</p><p class="small">gardening-q3004-a3005 · Демо: scripts/run_rag.py --question … · сохранённые ответы и URL доступны для показа без сети.</p>',
            "~60 с. Продемонстрировать запрос об орхидее и журнал источников. В отчёте показан и максимальный прирост оценки, но с оговоркой: даже такой ответ остаётся противоречивым. Демо не является доказательством выигрыша.",
        )
        slide(
            "09 / Почему важны ограничения",
            "Что объясняет ошибки — и что мы не доказали",
            "<ul><li>Фильтр принял square root за корень растения: ответ «9» превратился в предложение и нарушил формат.</li><li>Ссылки [n] есть лишь в 8/79 RAG-ответов test. Валидный номер ≠ подтверждённый факт.</li><li>Длинный ответ выигрывал в 65–68% решающих сравнений; это связь, не доказанная причина.</li><li>Повторный test, 15 совпадений general dev/test, возможные ошибки судей ограничивают выводы.</li></ul>",
            "~55 с. Не проверяли отдельно улучшенный роутер, dense retrieval, reranker или другой RAG prompt. Поэтому результат относится к этой конфигурации, а не ко всем RAG-системам.",
        )
        slide(
            "10 / Вывод",
            "Итог проекта — сильная исходная база",
            '<p class="lead">SFT, DPO и BM25-RAG не прошли правило замены базы.</p><p>RAG численно выше исторических SFT/DPO по тематическому судье, но ниже своего CPU-контроля. Сравнение разных backend не доказывает причинный выигрыш.</p><p>Фиксируем Qwen2.5-3B-Instruct без адаптера и без retrieval. Сохраняем код, веса по закреплённой ссылке, данные, ответы, оценки и отрицательный результат.</p><p class="notice">Дальнейшие идеи — только новый эксперимент с отдельной проверкой. Этот test не используется для тюнинга.</p>',
            "~45 с. Общая длительность примерно 9 минут. Финальный CPU запуск проверен; Colab T4 вариант подготовлен, но финальная RAG-серия на T4 не запускалась.",
        )

    css = """*{box-sizing:border-box}body{margin:0;background:#10221d;color:#eaf3e8;font:22px/1.45 system-ui,sans-serif}section{width:min(1200px,96vw);min-height:675px;margin:36px auto;padding:52px 65px;background:#17332a;border:1px solid #446250;position:relative;break-after:page}h1{font-size:46px;line-height:1.1;letter-spacing:-1.4px;margin:20px 0 30px;max-width:1000px}.kicker{font-size:15px;letter-spacing:3px;color:#b3d19a}.lead{font-size:30px}.notice{padding:14px 18px;border-left:4px solid #d4e99b;background:#254437;font-size:19px}.cards{display:flex;gap:20px}.cards>div{flex:1;padding:20px;background:#254437}.cards strong{font-size:38px;color:#d4e99b}.cards p{font-size:19px}.barrow{display:flex;align-items:center;gap:16px;margin:22px 0}.barrow>span{width:240px;font-size:20px}.track{flex:1;background:#304b40;height:28px}.track>div{height:100%;background:#b3d184}.flow{padding:30px;background:#254437;font-size:25px}li{margin:14px 0}table{width:100%;border-collapse:collapse;font-size:21px}td,th{border-bottom:1px solid #567260;padding:9px;text-align:left}td:last-child{max-width:320px;overflow-wrap:anywhere}blockquote{font-size:19px;white-space:pre-wrap;max-height:320px;overflow:auto;margin:15px 0;padding-left:24px;border-left:3px solid #b3d184}.small{font-size:17px}details{font-size:15px;color:#bdd0c4;margin-top:24px}nav{position:fixed;right:15px;bottom:12px;z-index:3}button{padding:10px;background:#d4e99b;border:0;cursor:pointer}@page{size:320mm 180mm;margin:0}@media print{body{background:white}section{width:320mm;height:180mm;min-height:0;margin:0;border:0;padding:12mm 16mm;overflow:hidden;print-color-adjust:exact;-webkit-print-color-adjust:exact}details,nav{display:none}blockquote{overflow:hidden}h1{font-size:40px}p,li{font-size:20px}}"""
    contents = "".join(
        f'<section id="s{i}"><div class="kicker">{k}</div><h1>{title}</h1>{body}<details><summary>Заметки докладчика</summary>{esc(note)}</details></section>'
        for i, (k, title, body, note) in enumerate(slides, 1)
    )
    page = (
        '<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Houseplant QA · Финальный проект</title><style>'
        + css
        + "</style><body>"
        + contents
        + '<nav><button onclick="window.print()">PDF / Печать</button></nav><script>let s=0;addEventListener("keydown",e=>{if(["ArrowRight","PageDown","ArrowLeft","PageUp"].includes(e.key)){e.preventDefault();s=Math.max(0,Math.min(9,s+(["ArrowRight","PageDown"].includes(e.key)?1:-1)));document.querySelectorAll("section")[s].scrollIntoView({behavior:"smooth"})}})</script></body></html>'
    )
    (dest / "presentation.html").write_text(page)
    report = f"""# Финальный этап — RAG поверх Qwen2.5-3B-Instruct

**Статус:** {status}.

## 1. Постановка задачи

Англоязычные ответы об уходе за растениями с сохранением общих способностей. Финальное задание в `tasks.md` требует завершающую итерацию, рабочее демо, код, веса, данные и PDF-презентацию до 10 слайдов / 10 минут. Отдельный финальный отчёт не обязателен; этот документ сопровождает эксперимент в стиле предыдущих Markdown-отчётов.

## 2. Что выполнено в РК1 и РК2

РК1: данные Gardening SE, baseline-ответы, автоматическая проверка и примеры, OpenRouter judge, SFT JSONL, QLoRA и safetensors, plant/general сравнение. В SFT v2 отобраны 1 060 пар; общие способности сохранились, тематическое качество снизилось. Подробности и ссылки на адаптеры: `reports/rk1_report.md`.

РК2: 600 on-policy промптов, кандидаты SFT, preference-пары с подтверждением обоих порядков, три DPO-прогона, dev-выбор, количественное и качественное сравнение. Test win rate DPO против SFT 0.513, bootstrap CI [0.449, 0.582]; гипотеза не подтверждена. Подробности: `reports/rk2_report.md`, `results/eval_dpo/summary.md`.

Исторический test (T4 NF4):

| Вариант | Судья plant+garden /8 | General accuracy |
|---|---:|---:|
| Base | 6.78 | 0.819 |
| SFT S2 | 3.95 | 0.850 |
| DPO selected | 4.00 | 0.856 |

Это ухудшение тематического качества, а не всех метрик. До подтверждённого выигрыша RAG модель проекта — база.

## 3. Гипотеза и реализация

Доступ к отобранным экспертным ответам во время генерации улучшит базовую модель без изменения весов. Корпус строго из SFT train: {audit.get("questions", "—")} вопросов, {audit.get("chunks", "—")} фрагментов. Проверены question_id, точные нормализованные дубликаты вопросов/ответов и Jaccard ≥0.85 по словам вопросов относительно всех plant/garden dev/test. Это не гарантирует отсутствия семантически близких вопросов. Исходные URL и CC BY-SA сохранены; тексты фрагментов получены разбиением и нормализацией пробелов.

Детерминированный BM25: top-3 из разных вопросов, 180 слов / фрагмент, перекрытие 30, k1=1.5, b=0.75, score ≥3, минимум два общих слова. Тематический фильтр смотрит только на текст запроса, одинаков для general и демо. Лексический фильтр может пропускать вопросы без явных тематических слов; доля retrieval сохраняется. При превышении 4096 токенов удаляется последний фрагмент, вопрос не обрезается.

## 4. Контролируемое сравнение

Base и RAG используют одинаковый системный промпт, backend, веса, семплирование T=0.2 / top_p=0.9, максимум 512 токенов и seed по ID вопроса. Отличается только контекст источников. CPU использует официальный Qwen GGUF Q4_K_M (revision закреплён), Colab — NF4 исходной модели. Для каждого запуска сохраняются SHA256 весов/данных/кода и версии пакетов; несовместимое продолжение запрещено. Старые NF4-результаты SFT/DPO — исторические, они не изолируют эффект RAG от backend и семплирования.

Выбор только на dev: рост среднего судьи, падение general ≤5 п.п., отсутствие роста critical. Дополнительно два семейства попарных судей, оба порядка, bootstrap CI. После полной dev-оценки test разблокируется. Подтверждение на test: нижняя граница CI основного судьи >0.5 и win rate второго >0.5. При неполном покрытии победитель не выбирается. Для замены базы требуются также test guard и отсутствие роста critical. Test уже использовался в РК1/РК2, поэтому это повторная оценка на известном benchmark, не новый untouched holdout.

## 5. Результаты финальной итерации

{status}. Папка запуска: `{args.run_dir}`.

```json
{json.dumps({"dev": dev.get("decision"), "test": test.get("decision")}, ensure_ascii=False, indent=2)}
```

{quantitative}

{qualitative}

Полные метрики, coverage, general по категориям, latency, усечения, доля retrieval, длина ответов и зависимость побед от длины: `summary_dev.json`, `summary_test.json` после оценки. Отсутствие ключа OpenRouter не заменяется эвристической оценкой полезности. Материалы следует пересобрать после завершения измерений.

## 6. Демо и воспроизведение

CPU smoke выполнен, если присутствует `results/rag_cpu_smoke/runtime_benchmark.json`: base 217 токенов за 18.7 с, RAG 255 токенов за 38.1 с; наблюдавшаяся память процесса около 2.3 ГБ. Нативная сборка сначала завершилась SIGILL; рабочая сборка ограничена AVX2. Это измерения одного запроса, не средняя скорость всего benchmark. Smoke также выявил ошибку RAG: скопление воды на дне было ошибочно названо признаком сухой коры. Работоспособность не доказывает качество, поэтому положительный вывод отложен до оценки.


См. `reports/final/README.md`. Демо генерирует ответы обеих веток и сохраняет полный retrieval trace со ссылками. Резерв — сохранённые JSONL-ответы; для защиты рекомендуется дополнительно записать скринкаст. HTML-презентация автономна; PDF экспортируется Playwright или через печать браузера. Финальные веса при выборе базы или RAG одинаковы: исходный Qwen, официальный GGUF скачивается по закреплённой revision; SFT/DPO адаптеры остаются артефактами экспериментов по ссылкам старых отчётов.

## 7. Ограничения и вывод

Поиск по форуму не гарантирует правильность; перенос чужих условий, лексические пропуски и нерелевантные фрагменты способны ухудшить ответ. Наличие ссылки не равно проверке entailment. Автопроверка отслеживает выдуманный личный опыт, но не всю фактическую корректность. Судьи могут предпочитать длину и стиль; поэтому сохраняются второй судья и диагностика длины. Итог RAG нельзя формулировать до полного измерения. При отрицательном результате сохраняется база, без тюнинга по test.
"""
    if complete and run.name == "rag_cpu_v1":
        report = (
            (ROOT / "scripts/templates/rag_v1_final_report.md")
            .read_text()
            .replace("{{QUANTITATIVE}}", quantitative)
            .replace("{{QUALITATIVE}}", qualitative)
        )
    (dest / "final_report.md").write_text(report)
    if args.pdf:
        browser_tmp = ROOT / ".cache/browser-tmp"
        browser_tmp.mkdir(parents=True, exist_ok=True)
        os.environ["TMPDIR"] = str(browser_tmp)
        local_libs = [
            ROOT / ".cache/system-libs/root/usr/lib/x86_64-linux-gnu",
            ROOT / ".cache/system-libs/root/lib/x86_64-linux-gnu",
        ]
        if all(p.exists() for p in local_libs):
            os.environ["LD_LIBRARY_PATH"] = (
                ":".join(map(str, local_libs))
                + ":"
                + os.environ.get("LD_LIBRARY_PATH", "")
            )
            fontdir = ROOT / ".cache/system-libs/root/usr/share/fonts"
            fontcfg = ROOT / ".cache/fonts.conf"
            fontcfg.write_text(
                f"<fontconfig><dir>{fontdir}</dir><cachedir>{ROOT}/.cache/fontconfig</cachedir></fontconfig>"
            )
            os.environ["FONTCONFIG_FILE"] = str(fontcfg)
        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, args=["--no-sandbox"])
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            page.goto((dest / "presentation.html").as_uri())
            page.pdf(
                path=str(dest / "presentation.pdf"),
                print_background=True,
                prefer_css_page_size=True,
            )
            page.locator("section").first.screenshot(
                path=str(dest / "presentation_preview.png")
            )
            browser.close()
    print(dest / "presentation.html")
    print(dest / "final_report.md")


if __name__ == "__main__":
    main()
