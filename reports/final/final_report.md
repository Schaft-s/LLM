# Финальный проект: SFT, DPO и RAG для помощника по уходу за растениями

**Автор:** Фирсов Сергей. **Дата:** 17 декабря 2026. **Финальные эксперименты:** BM25 на CPU (`rag_cpu_v1`) и гибридный RAG на T4 (`rag_hybrid_colab_v1`). **Модель проекта:** `Qwen/Qwen2.5-3B-Instruct` без адаптера и без RAG.

## 1. Задача и главный результат

Проект — англоязычный текстовый QA-помощник по уходу за комнатными и садовыми растениями. Требовалось улучшить тематические ответы, сохранив общие способности модели. На РК1 выполнено SFT, на РК2 — DPO поверх SFT. Обе итерации уступили исходной базе по тематической оценке. В финальной итерации проверен альтернативный способ использования экспертных ответов: передавать их в контексте через RAG, не изменяя веса.

**Гипотеза финального этапа не подтвердилась.** На test RAG получил 5.29/8 против 6.58/8 у базы на том же CPU backend. Win rate RAG с учётом половины ничьих составил 17.7% у GPT-4o-mini и 24.1% у Gemini; оба bootstrap-интервала лежат ниже 50%. На dev правило выбора также не выполнено. Итог проекта — исходная база. Отрицательный результат относится к проверенному BM25+prompt варианту, а не к RAG в целом. Следующая итерация, гибридный поиск на T4, показала качество примерно на уровне своего контроля (6.380 против 6.392 на dev), но не дала оснований заменить базу. Подробности — в разделе 9.

В `tasks.md` для финала требуются завершающая итерация, работающая демонстрация, код, веса, данные и PDF-презентация до 10 слайдов / 10 минут. Отдельный финальный отчёт не обязателен; этот документ дополняет презентацию в формате прежних Markdown-отчётов.

## 2. Что выполнено в двух рубежных контролях

| Этап | Выполненная работа | Результат |
|---|---|---|
| РК1 | Постановка задачи, baseline-ответы, автоматическая проверка и примеры, OpenRouter judge, Gardening SE JSONL, QLoRA SFT, сохранение/загрузка адаптера, plant/general сравнение | Ни один SFT-чекпоинт не прошёл правило выбора; сохранена база |
| РК2 | 600 on-policy промптов, кандидаты своей SFT-модели, preference-пары, три комбинации beta/LR, DPOTrainer, количественная и качественная оценка, два попарных судьи | DPO ≈ SFT; гипотеза выигрыша не подтверждена; сохранена база |
| Финал | Train-only BM25-корпус, CPU-инференс Qwen, независимый контроль base, RAG, полная dev/test оценка, демо, отчёт и презентация | RAG уступил своему контролю; сохранена база |

В SFT v2 использованы 1 060 отобранных пар. Общие способности не ухудшились, но тематическая оценка заметно снизилась. DPO использовал замороженный SFT-адаптер в качестве эталона; test win rate против SFT — 0.513, 95% CI [0.449, 0.582]. Детали, кривые и ссылки на LoRA-веса: [РК1](../rk1_report.md), [РК2](../rk2_report.md).

Исторический test на T4 NF4 и новая CPU-серия:

| Серия | Вариант | Судья plant + garden /8 | General accuracy |
|---|---|---:|---:|
| РК1/РК2, T4 NF4 | Base | 6.78 | 81.9% |
| РК1/РК2, T4 NF4 | SFT S2 | 3.95 | 85.0% |
| РК2, T4 NF4 | Выбранный DPO | 4.00 | 85.6% |
| Финал, CPU Q4_K_M | Base | 6.58 | 78.1% |
| Финал, CPU Q4_K_M | Base + RAG | 5.29 | 77.5% |

RAG численно выше исторических SFT/DPO по тематическому судье, но это сравнение разных backend и реализаций семплирования. Причинный вывод о RAG делается по последним двум строкам: он ухудшил свой контроль на 1.29 балла. Разницу между CPU и прежней T4-базой нельзя приписывать только квантизации. Более высокий результат, чем у неудачного SFT, сам по себе не основание заменить исходную базу.

## 3. Данные и устройство RAG

Источник — Gardening Stack Exchange, тот же экспертный корпус, что использовался в SFT v2. В индекс вошли **1 004 уникальных вопроса, 1 060 ответов, 1 631 фрагмент**. Это позволяет проверить другой способ использования уже отобранных данных. Качество отбора не гарантирует релевантность найденного фрагмента новому вопросу.

Корпус строится только из `data/sft_v2/sft_train.jsonl` и metadata-sidecar. Исключения проверены относительно всех 158 plant/garden dev/test вопросов: group_id, точные нормализованные тексты вопросов и ответов, Jaccard ≥0.85 по словам вопросов. Дополнительных исключений не потребовалось: train уже был отделён. Это защита от перечисленных видов утечки, а не доказательство отсутствия любых семантических дубликатов. Исходные URL и CC BY-SA сохранены. Тексты модифицированы разбиением и нормализацией пробелов.

| Параметр | Значение |
|---|---|
| Поиск | BM25, k1=1.5, b=0.75; без embedding-модели |
| Фрагменты | 180 слов, перекрытие 30 |
| Выдача | До 3 фрагментов из разных вопросов |
| Порог | Score ≥3, минимум два общих значимых слова |
| Маршрутизация | Фиксированный словарь тематических слов; только текст запроса |
| Контекст | 4 096 токенов, включая запас на ответ; при переполнении удаляется последний источник, вопрос не обрезается |
| Инструкция | Считать выдержки данными, не переносить чужие условия, игнорировать нерелевантные тексты, указывать неопределённость и цитировать [n] |

Фильтр применяется одинаково к plant, garden, general и демо; метки набора не используются для маршрутизации. Контекст реально передан в 78/79 тематических dev и 75/79 test ответов, а также в 6/80 general dev и 7/160 general test ответов. Наличие контекста — покрытие поиска, не recall релевантных документов: отдельной ручной разметки релевантности нет.

Артефакты: `configs/rag.yaml`, `data/rag/corpus.jsonl`, `data/rag/audit.json`, `data/rag/retrieval_coverage.json`.

## 4. Протокол эксперимента и его проверка

Обе ветки используют официальный Qwen GGUF Q4_K_M, revision `7dabda4d13d513e3e842b20f0d435c732f172cbe`, llama-cpp-python 0.3.18, один системный промпт, T=0.2, top_p=0.9, максимум 512 новых токенов и seed, вычисленный по ID вопроса. Веса не дообучаются. Различаются retrieved-контекст и инструкция его использования; поэтому оценивается весь RAG-вариант, а не изолированный эффект BM25 отдельно от промпта.

На dev: 39 plant + 40 garden вопросов, 80 general; на test: 39 + 40 тематических, 160 general. General оценивается прежним автоматическим скорером. Тематические ответы проверяются на выдуманный личный опыт и судьёй GPT-4o-mini по четырём критериям 0–2: факты, соответствие контексту, практичность, калиброванная неопределённость. Critical-error flag учитывается отдельно. Попарные судьи — GPT-4o-mini и Gemini 3.1 Flash Lite, оба порядка ответов. Silent provider fallback запрещён.

Правило dev: средний судья должен вырасти, general не должен упасть более чем на 5 п.п., critical не должен увеличиться. Test запускается после полного dev и фиксации решения; конфигурация по test не менялась. Для подтверждения гипотезы нижняя граница 95% bootstrap CI главного судьи должна быть >0.5, а win rate второго — >0.5. Win rate = (W + 0.5 × T) / N; bootstrap выполняется по вопросам после объединения двух порядков, 2 000 повторов. Сырые вердикты разных порядков не считаются независимыми наблюдениями.

**Аудит завершён без расхождений:** 796 генераций, 316 абсолютных оценок, 316 пар «вопрос × судья × split», то есть 632 исходных попарных вердикта. Проверены уникальность и полнота ID, соответствие промптов исходным наборам, соответствие оцениваемых ответов генерациям, средние оценки, accuracy, critical, автопроверка, W/T/L, win rate и интервалы. Хеши замороженных данных, корпуса, кода инференса и runner совпали с manifest. Проверка не является повторной экспертной разметкой всех ответов.

Источник сверки: `results/rag_cpu_v1/audit_final.json`; воспроизведение — `python scripts/audit_rag_results.py`. API для этой проверки не нужен.

## 5. Количественные результаты

### Dev

| Вариант | Судья /8 | General | Critical | Автопроверка | Медиана слов | Медиана секунд |
|---|---:|---:|---:|---:|---:|---:|
| base | 6.481 | 0.800 | 0.013 | 1.000 | 236.000 | 45.710 |
| rag | 5.392 | 0.787 | 0.076 | 1.000 | 205.000 | 38.714 |

| Судья | W / T / L | Win rate RAG | 95% CI | Побеждает длинный | Полнота |
|---|---|---:|---|---:|---|
| gpt4omini | 3 / 16 / 60 | 0.139 | [0.082, 0.196] | 0.746 | True |
| gemini | 13 / 17 / 49 | 0.272 | [0.190, 0.354] | 0.629 | True |

### Test

| Вариант | Судья /8 | General | Critical | Автопроверка | Медиана слов | Медиана секунд |
|---|---:|---:|---:|---:|---:|---:|
| base | 6.582 | 0.781 | 0.038 | 1.000 | 256.000 | 92.606 |
| rag | 5.291 | 0.775 | 0.051 | 1.000 | 244.000 | 127.240 |

| Судья | W / T / L | Win rate RAG | 95% CI | Побеждает длинный | Полнота |
|---|---|---:|---|---:|---|
| gpt4omini | 3 / 22 / 54 | 0.177 | [0.120, 0.247] | 0.649 | True |
| gemini | 12 / 14 / 53 | 0.241 | [0.165, 0.323] | 0.677 | True |

### Решение на dev и подтверждение на test

На dev судья снизился с 6.481 до 5.392, general — с 64/80 до 63/80 (−1.25 п.п.), critical вырос с 1/79 до 6/79. General guard пройден, два остальных условия — нет. **На dev выбрана база.**

На test судья снизился с 6.582 до 5.291. General: 125/160 → 124/160 (−0.625 п.п.). Critical: 3/79 → 4/79; для этой разницы в один случай отдельная статистическая значимость не заявляется. Автопроверка no_invented_experience — 100% у обеих веток. Она подтверждает соблюдение одного поведенческого ограничения, а не общую корректность советов.

GPT-4o-mini: RAG W/T/L = 3/22/54, win rate 0.177, CI [0.120, 0.247]. Gemini: 12/14/53, win rate 0.241, CI [0.165, 0.323]. Оба интервала ниже 0.5. **Гипотеза выигрыша RAG не подтверждена: заранее заданный критерий не выполнен; модель проекта остаётся базой.**

### Где потеряно качество

| Test, критерий 0–2 | Base | RAG |
|---|---:|---:|
| Фактическая корректность | 1.658 | 1.241 |
| Соответствие контексту | 1.937 | 1.544 |
| Практичность | 1.873 | 1.392 |
| Калиброванная неопределённость | 1.114 | 1.114 |

Снижение видно в обоих доменах: plant 6.692 → 5.410, garden 6.475 → 5.175. Наибольшая потеря — практичность; фактическая и контекстная оценки также падают. Неопределённость в среднем не улучшилась. Эти агрегаты показывают профиль изменений, но не устанавливают отдельный причинный вклад поиска, промпта или способности модели использовать контекст.

### General, ссылки, длина и время

Единственный correct→wrong переход на dev и test — одна и та же формулировка: “What is the square root of 81? Reply with only the integer.” База отвечает `9`, RAG — `The square root of 81 is 9.`. Слово `root` активирует поиск по растениям, подключаются три нерелевантных источника, ответ нарушает формат. Числовой ответ верен: это регрессия следования инструкции, а не арифметики. Остальные category accuracy совпали, wrong→correct нет, тематических отказов в general не выявлено.

Явные ссылки вида [n] присутствуют только в 2/79 RAG-ответов dev и 8/79 test. Все найденные номера входят в диапазон переданных источников; значение citation_valid_rate=1 нельзя интерпретировать как доказанную опору каждого утверждения на источник. Полная атрибуция выдачи доступна отдельно в JSONL.

Медиана длины test: 256 слов у базы, 244 у RAG. Более длинный ответ победил в 64.9% решающих сравнений GPT-4o-mini и 67.7% Gemini (без ничьих и равной длины). Это корреляция, а не доказательство length bias как причины поражения RAG. Доля усечённых тематических test-ответов: 5/79 у базы, 1/79 у RAG.

Медиана времени тематического test-ответа — 92.6 с у базы и 127.2 с у RAG. На dev она составляла 45.7 и 38.7 с соответственно. Ветки запускались последовательно, нагрузка сервера менялась, поэтому эти значения не являются чистым benchmark производительности RAG. Полный цикл занял около 12 ч 30 мин: с 16.12 16:36 до 17.12 05:05 UTC.

## 6. Качественный анализ

Ниже показаны максимальное снижение и максимальное увеличение абсолютной оценки на test. Это контрастные примеры, а не случайная или репрезентативная выборка. Полные ответы и выдача сохранены в исходных JSONL.

### Пример gardening-q3004-a3005

Вопрос: Why are my squash's leaves drooping?

This past growing season (2011) I was growing squash. Often I would find that the leaves had drooped (lost rigidity). Watering the plant seemed to help; but I'm not sure if there is a causal link there. The season was a particularly dry and hot season. What is the cause of this droop?

Base (8/8), фрагмент ответа:

> The drooping of squash leaves can be caused by several factors, especially in a dry and hot season like the one you described. Here are some potential causes:
>
> 1. **Water Stress**: As you mentioned, water stress can cause leaves to droop. If the soil is consistently dry, the plant may not be able to take up enough water, leading to leaf drooping. Ensuring the soil remains moist but not waterlogged is important.
>
> 2. **Heat Stress**: High temperatures can cause plants to wilt, especially if they are not accustomed to such conditions. The heat can cause the plant to lose water more quickly than it can be replenished, leading to drooping leaves.
>
> 3. **Nutrient Deficiency**: Lack of certain nutrients, such as nitrogen, can also lead to leaf drooping. If the soil is nutrient-poor or if the plant is not receiving adequate nutrients, it may exhibit this symptom.
>
> 4. **Pest Infestation**: Pests like aphids, spider mites, or squash bugs can suck the sap from the leaves, causing them to droop and become weak. Inspect the leaves for signs of pests or their damage.
>
> 5. **Diseases**: Certain diseases can cause leaf drooping. For example, powdery mildew or bacterial wilt can affect the plant's ability to maintain proper turgor pressure in the leaves.
>
> Given that you mentioned watering helped, it suggests that the issue might be related to water stress. However, if the problem persists, it wou

RAG (2/8), фрагмент ответа:

> The provided excerpts do not contain information specifically related to your question about why squash leaves are drooping. The excerpts discuss money plants, house plant watering habits, and preventing overwatering and leaf burn in plants. Therefore, there is insufficient evidence to answer your question about squash leaves drooping.

Обоснование судьи: The candidate answer fails to address the user's question about the drooping leaves of squash specifically. It incorrectly states that the provided excerpts do not relate to the question, while in fact, the issue of wilting due to lack of water is relevant. The answer does not provide any actionable advice or context specific to squash care, nor does it acknowledge the user's situation adequately.

### Пример gardening-q26651-a26653

Вопрос: Do all plants emit CO2 at night and day?

Do all plants emit CO2 at night? I heard that plants do respiration all the time but in sunlight they utilises more CO2 and releases more oxygen. During day with sunlight: CO2>Oxygen. At night or plants that are in shade, they don't produce oxygen at all but produce CO2? Correct?

Also, If suppose a tree is getting light but only one part, What will be the consequence of this?

(I am okay if this question migrates to Biology if this is not suited here)

Base (2/8), фрагмент ответа:

> Plants do not emit CO2 at night. During the day, plants perform photosynthesis, which involves absorbing CO2 from the air and releasing oxygen. At night, plants undergo respiration, which requires CO2 and releases oxygen. However, they do not produce as much CO2 as they do during the day. So, during the night, the CO2 levels in the air around the plant increase, while the oxygen levels decrease.
>
> Regarding your second question, if a tree is receiving light but only one part of it, the part that is shaded will not be able to perform photosynthesis effectively. This part of the tree will continue to respire, consuming CO2 and producing more CO2. As a result, the shaded part of the tree will have higher CO2 levels and lower oxygen levels compared to the illuminated parts. The illuminated parts will continue to absorb CO2 and release oxygen, contributing to a more balanced CO2 and oxygen environment overall.

RAG (5/8), фрагмент ответа:

> Based on the information provided in the excerpts, not all plants emit CO2 at night and day. Plants do respiration all the time, which means they take in CO2 and release oxygen. During the day, when plants are exposed to sunlight, they take in CO2 and release oxygen. At night, when plants are not exposed to sunlight, they continue to take in CO2 and release oxygen, but the amount is generally less than during the day. So, during the night, plants do not produce oxygen at all but continue to produce CO2.
>
> Regarding the second part of your question, if a tree is getting light but only one part of it, the consequences would depend on the specific plant and its ability to distribute resources. Some plants can compensate by redirecting resources to the shaded parts, but others might not be able to. The overall health and growth of the tree would be affected, potentially leading to uneven growth or reduced vigor. It's important to note that the specific effects would vary depending on the species and the extent of the shading.

Обоснование судьи: The answer contains some factual inaccuracies regarding plant respiration. While it correctly states that plants respire CO2 and release oxygen during the day, it incorrectly claims that plants take in CO2 and release oxygen at night. In reality, plants respire at night, taking in oxygen and releasing CO2, but the amount of CO2 released is less than during the day. The context of the question is well addressed, and the answer provides a practical understanding of the consequences of uneven light exposure on a tree, although it could be clearer about specific actions to take.

### Интерпретация примеров

В вопросе о поникших листьях тыквы RAG нашёл материалы о Pilea, поливе комнатных растений и пальме/монстере. Вместо ответа с учётом жары и засухи модель сослалась на недостаточность выдержек. Падение 8 → 2 показывает потерю полезности; оно не доказывает, что все советы базы безошибочны.

В вопросе о CO₂ оценка RAG выросла с 2 до 5, но оба ответа содержат внутренние противоречия; RAG одновременно утверждает выделение кислорода ночью и его отсутствие. Поэтому +3 балла нельзя выдавать за исправление ботанической ошибки. Обоснование gpt-4o-mini тоже нельзя считать проверенным эталоном. Это ограничение автоматического судьи, а не основание менять оценки задним числом. Примеры выбраны после завершения test только для разбора, конфигурация по ним не менялась.

В smoke-вопросе об орхидее RAG дополнительно связал скопление воды на дне с сухостью коры — ошибочный вывод. Это показывает, почему работающий retrieval trace сам по себе не подтверждает качество ответа. Совокупность примеров согласуется с объяснением: лексический поиск возвращает близкие по словам, но отличающиеся условиями случаи; малая модель иногда чрезмерно ограничивается выдержками или переносит неподходящий контекст. Это объяснение требует отдельной абляции для причинного подтверждения.

## 7. Реализация, проблемы и воспроизведение

CPU — приоритетный вариант пользователя. Готовый wheel оказался несовместим с libc сервера; выполнена сборка из исходников. Native-сборка загрузила веса, но завершилась SIGILL. Рабочая сборка ограничена AVX2, без native/AVX512/AMX. Наблюдавшаяся память процесса — около 2.3 ГБ. Один smoke-запрос: base 217 токенов за 18.7 с, RAG 255 токенов за 38.1 с; это не оценка средней задержки полного набора.

Во время прогона CPU-нагрузка сильно выросла: отдельные ответы занимали 5–15 минут. Возобновляемые JSONL и кэш судей сохранили результаты. Полная серия всё же завершена; статусы, конфиги, SHA256 и версии пакетов находятся в `results/rag_cpu_v1/` и `results/rag_cpu_smoke/environment.txt`. Значения секретов в отчёты не включаются.

| Артефакт | Путь |
|---|---|
| Конфигурация, pinned model revision | `configs/rag.yaml` |
| Корпус и аудит исключений | `data/rag/` |
| Поиск и инференс | `src/rag/` |
| Полный цикл | `scripts/run_final_experiment.py` |
| Генерации, оценки, pairwise, решения | `results/rag_cpu_v1/` |
| Независимая сверка сохранённых метрик | `scripts/audit_rag_results.py`, `audit_final.json` |
| Инструкция CPU, демо, экспорт | [README](README.md) |
| Резерв Colab T4 | `notebooks/final_rag_colab.ipynb` |
| Презентация | [HTML](presentation.html), [PDF](presentation.pdf) |
| Финальные CPU-веса | `artifacts/weights/qwen2.5-3b-instruct-q4_k_m.gguf` (скачиваются по pinned revision, не хранятся в Git) |

Описанная выше BM25-серия фактически выполнена на CPU. Отдельный расширенный Colab T4 прогон с гибридным поиском завершён на dev и описан в разделе 9. SFT/DPO safetensors остаются артефактами РК1/РК2 по ссылкам старых отчётов. Для выбранной модели новые адаптеры не нужны.

Демо: `python scripts/run_rag.py --out-dir results/rag_cpu_demo --question 'My Phalaenopsis orchid is in bark in a pot. How can I tell when it needs watering?'`. Показываются обе ветки и URL источников; выбранный вариант продукта — base. При нагрузке сервера можно показать сохранённые ответы и trace, но для полноценной резервной демонстрации стоит отдельно записать скринкаст: он в рамках этого прогона не создавался.

## 8. Ограничения исследования

1. Тематический test уже анализировался в РК1/РК2: это повторный benchmark, а не новый нетронутый holdout. Конфигурация RAG по нему не подбиралась.
2. Проверка обнаружила **15 точных совпадений текстов вопросов между general dev и general test**. Список сохранён в `audit_final.json`. General не использовался для обучения, но dev/test здесь не полностью независимы. Переоценивать убедительность переноса на новые задачи нельзя. Данные и знаменатели после эксперимента не менялись.
3. LLM-as-judge может ошибаться, предпочитать стиль и длину; в разобранном CO₂-примере даже прирост оценки не означает правильного ответа. Два судьи и перестановки снижают зависимость от одного оценщика, но не заменяют экспертную проверку.
4. Нет эталонной разметки релевантности retrieval и проверки entailment всех цитат. Наличие URL не доказывает обоснованность совета.
5. CPU Q4 и исторический T4 NF4 различаются backend и семплированием. Их сравнение описательное. Время генерации зависит от нагрузки и порядка запуска.
6. Гибридный поиск проверен как комплексная конфигурация, без отдельных абляций роутера, RAG-инструкции, reranker и dense retrieval. Расширенный прогон на T4 выполнен только на ранее изученном dev; самостоятельного test для гибрида нет.

## 9. Следующая итерация: гибридный RAG на Colab T4

На том же train-only корпусе объединили BM25 и BGE-small через RRF, переранжировали кандидатов MiniLM и отфильтровали слабый контекст. Base и Hybrid сравнивали на одном Qwen2.5-3B-Instruct с NF4 на T4. Генерация заняла 43.1 минуты; покрытие полное: 39 plant + 40 garden + 80 general вопросов на вариант. В отсутствие контекста гибрид переиспользовал тот же ответ базы.

| Метрика, dev | Base | Hybrid |
|---|---:|---:|
| Plant + garden, судья /8 | 6.392 | 6.380 |
| Plant, судья /8 | 6.308 | 6.436 |
| Garden, судья /8 | 6.475 | 6.325 |
| General | 64/80 (80%) | 64/80 (80%) |
| Критические ошибки | 2 | 2, на тех же вопросах |

Контекст добавился на 33 из 79 тематических вопросов (20 plant, 13 garden) и ни на одном из 80 общих. GPT-4o-mini дал гибриду 4 победы, 66 ничьих и 9 поражений; Gemini — 11, 53 и 15. Ни один судья не показал выигрыша, а формальный dev-скрининг не пройден из-за отсутствия роста тематического балла. Новый T4-dev и старый CPU-test не сравниваются напрямую.

Два случая из трассировок разделяют источники ошибок:

- **Topsoil (`gardening-q38194-a38197`):** полезный фрагмент был в кандидатах, но оказался 9-м после переранжирования. В промпт попали материалы о горшечном и магазинном грунте. Гибридный ответ потерял 4 балла относительно базы. Это ошибка отбора контекста, а не отсутствие полезной информации у поиска в этом примере.
- **Семена гибридной брокколи (`gardening-q7689-a7701`):** фрагмент о наследовании попал в промпт, но 3B-модель добавила неподтверждённый вывод о возможности появления другого вида. Это ошибка использования контекста после поиска.

Артефакты: [полная сводка](../../results/rag_hybrid_colab_v1/summary.json), [ответы и трассировки](../../results/rag_hybrid_colab_v1/), [выполненный ноутбук](../../results/hybrid_rag_t4_dev_executed.ipynb), [ноутбук для запуска](../../notebooks/hybrid_rag_t4_dev.ipynb).

## 10. Финальный вывод

Ни SFT, ни DPO, ни две версии RAG не дали оснований заменить исходную модель. BM25 уступил своему контролю на CPU-test; гибрид оказался примерно на уровне базы на T4-dev. Разбор показал как ошибки ранжирования, так и ошибки генерации при доступном полезном контексте.

**Финальная модель проекта — Qwen2.5-3B-Instruct без адаптера и без retrieval.** Следующие проверки стоит развести: сначала дать той же модели вручную отобранный полезный фрагмент, затем сравнить 3B и более сильную модель на одинаковых источниках. Возможный выигрыш сильной модели остаётся гипотезой; подтверждать его нужно на отдельной выборке.
