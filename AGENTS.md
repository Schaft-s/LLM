# AGENTS.md — Houseplant SFT (RK1, Colab-first)

## 0. Статус

- Версия: **0.4 — РК1, РК2 и финальный RAG завершены**.
- Дата: **2026-12-17**.
- Исследование данных: `DATASET_RESEARCH.md`, `DATASET_AUDIT.json` (источник правды по счётчикам).
- РК1: отчёт `reports/rk1_report.md`; ни один SFT-чекпоинт не прошёл правило, выбрана база.
- РК2: прогон на T4 выполнен, отчёт `reports/rk2_report.md`; DPO ≈ SFT, гипотеза не подтверждена, модель проекта — база. Сдаваемый стек — **Colab T4**.

## 1. Задача РК1

**Англоязычный текстовый QA-помощник по уходу за комнатными/горшечными декоративными растениями**, с жёстким контролем сохранения общих способностей.

Обязательный комплект сдачи:

1. Тема и задача зафиксированы.
2. 1–2 baseline-ответа базы сохранены.
3. Одна автопроверка + pass/fail примеры.
4. LLM-as-judge (OpenRouter).
5. SFT JSONL.
6. Дообучение + LoRA safetensors.
7. Сравнение base vs SFT: plant **и** general.
8. Репозиторий, отчёт 5–10 стр. (RU), код, данные, графики, метрики.

Код сдачи работает на **T4 в Google Colab** (`transformers` + `TRL` + `PEFT` + `bitsandbytes`). Mac M5 Pro 24GB — подготовка данных/скриптов и локальный smoke, не основной train.

## 2. Зафиксированные решения

| Решение | Выбор |
|---|---|
| База | `Qwen/Qwen2.5-3B-Instruct` |
| Данные | Оригинальный dump Gardening SE |
| Старт-фильтр | expanded tags → best Score>0 → без `<img>` → не closed (~838), затем эвристики text-sufficiency |
| Spot-review | 25 разнотипных keep/drop (оценка yield, не полный ручной корпус) |
| Splits | group split по `question_id`; plant_dev/test по 30–50; train ~400–700 после автофильтра |
| General | `general_dev` 80 / `general_test` 160; не входят в SFT |
| Судья | OpenRouter, фиксированная модель, рубрика 4×(0–2) = 0–8 |
| Язык | данные EN; отчёты RU |

**Non-goals РК1:** RAG, веб, мультимодальность, перевод корпуса, dual-path MLX↔PEFT, EcoSage/синтетика в первом прогоне, обучение отказам «только про растения».

## 3. Данные

Источник: [gardening.stackexchange.com.7z](https://archive.org/download/stackexchange/gardening.stackexchange.com.7z)  
SHA1 архива: `718db7040d0b608b1c969d4630d8bb95db87eec5`.

Expanded tags: `houseplants`, `indoors`, `container-gardening`, `containers`, `pots`, `succulents`, `cactus`, `orchids`, `ficus`, `african-violets`, `aloe`, `dracaena`, `peace-lily`, `monstera`, `philodendron`, `jade`, `spider-plant`.

Контракт JSONL (одна запись = один пример):

```json
{
  "id": "gardening-q{qid}-a{aid}",
  "group_id": "gardening-q{qid}",
  "messages": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ],
  "metadata": {
    "source": "gardening.stackexchange.com",
    "question_id": 0,
    "answer_id": 0,
    "source_urls": [],
    "licenses": [],
    "language": "en",
    "tags": [],
    "answer_origin": "human",
    "text_sufficient": true,
    "review_status": "auto_accepted"
  }
}
```

Метаданные можно вынести в sidecar; runtime для SFT читает `messages`. Загрузка через `datasets.load_dataset("json", ...)`.

## 4. Оценивание и выбор чекпоинта

**Автопроверка (главная для задания):** с SFT v2 — `no_invented_experience` (`src/eval/checkers.py`): свободный ответ на plant/garden-вопрос не заявляет личный опыт или свои растения («I've grown», «in my garden»); мнения и советы («I think», «I'd use») допустимы. Проверка «3 numbered steps» была в РК1 и снята: в данных ~3% списков, учить формату пришлось бы перегенерацией всего корпуса.

**Plant-оценка с SFT v2:** тема — все растения. `plant_dev/test` (39/39, комнатные, как в РК1) + `garden_dev/test` (40/40, остальные домены, отложены из отобранного пула и исключены из train).

**General suite:** 6 категорий коротких задач (arith, units, extract, logic, JSON/schema, stable facts) + ARC-Easy subset (dev←validation, test←test). Метрики: overall + per-category accuracy; correct→wrong / wrong→correct; refusals вне темы.

**Правило выбора чекпоинта (жёстко):**

1. `plant_dev` не хуже базы (или лучше); с SFT v2 — средняя оценка судьи по `plant_dev` ∪ `garden_dev`.
2. `general_dev` не падает **больше чем на 5 п.п.** относительно базы.
3. При конфликте — более мягкий чекпоинт / короче train; если ничего не проходит — оставить base и честно описать в отчёте.

**Judge:** факты / контекст / практичность / калиброванная неопределённость; critical-error flag отдельно. Ключ только в `OPENROUTER_API_KEY`. Без silent provider fallback в сравниваемой серии.

База и адаптер сравниваются с одинаковыми: model id/revision, tokenizer, chat template, system prompt, decoding, quantization backend.

## 5. Обучение (Colab T4)

- B0: база без адаптера.
- S1: один основной QLoRA SFT на `plant_train`.
- S2: только при регрессии general — меньше steps/LR **или** ~10–20% `general_replay_train` (не из dev/test).

Ориентиры после pilot: seq 512–1024, LoRA rank 8–16, LR ~1e-4, 1–2 эпохи. Pilot 10–20 steps → save/reload → 1 генерация, затем S1.

## 6. Структура репозитория

```text
AGENTS.md
README.md
DATASET_RESEARCH.md
DATASET_AUDIT.json
configs/
src/data/
src/eval/
src/train/
scripts/
notebooks/rk1_colab.ipynb
notebooks/rk2_dpo_colab.ipynb
tests/
data/raw/          # gitignored
data/processed/
reports/
```

## 7. Роли

- **Coordinator:** этот файл, README, отчёт, запрет тюнинга по test.
- **Data:** `src/data/`, manifests, plant JSONL.
- **Eval:** `src/eval/`, general suite, judge, aggregation.
- **Train:** `src/train/`, Colab notebook, save/reload.

Один `run_id` на эксперимент. Не заполнять неизвестные поля догадками в отчёте.

## 8. РК2 — DPO поверх SFT

Задача: preference-датасет из ответов своей SFT-модели → DPO (`DPOTrainer`) с подбором beta / LR → SFT vs DPO количественно (судья, win rate) и качественно → отчёт 5–10 стр. (RU) `reports/rk2_report.md`. Все параметры — `configs/dpo.yaml`, менять только до первого прогона на T4.

| Решение | Выбор |
|---|---|
| Политика и эталон DPO | SFT-адаптер S2 (`s2_sft_v2`); эталон — второй замороженный адаптер PEFT, не база |
| Промпты | 600 вопросов SE вне SFT-train и dev/test: 300 комнатных, 300 садовых (`data/dpo/prompts.jsonl`) |
| Кандидаты | on-policy, k=4, T=0.8, top_p=0.95, ≤512 токенов |
| Разметка | Haiku 5.5, рубрика 4×(0–2) + critical (другое семейство, чем судья оценки) |
| Пара | chosen: не critical / не обрезан / без цикла и выдуманного опыта, ≥4; rejected — худший; разрыв ≥2; подтверждение тем же судьёй в обоих порядках |
| DPO | sigmoid, QLoRA, 1 эпоха, bs 1 × GA 8; прогоны beta 0.1 × LR 5e-6 / 2e-5, beta 0.3 × LR 2e-5 |
| Оценка | base и SFT из `results/eval_s2` (те же конфиги); судья РК1 (gpt-4o-mini) + попарные gpt-4o-mini и gemini-3.1-flash-lite, оба порядка |

**Выбор DPO-прогона (только dev):** general_dev падает относительно базы не больше чем на 5 п.п.; среди прошедших — максимум судьи по plant_dev ∪ garden_dev; ничья → более ранний прогон.

**Гипотеза (test, один раз):** выбранный DPO выигрывает у SFT попарно — у главного судьи нижняя граница bootstrap 95% CI win rate > 0.5, у второго судьи win rate > 0.5. Отчитываться и при неподтверждении.

DPO заменяет базу как модель проекта, только если проходит правило раздела 4 против базы. В отчёте отдельно — связь побед с длиной ответа (в калибровке base vs S2 побеждал более длинный ответ в 78–88% решающих сравнений).

**Non-goals РК2:** reward model / PPO, ручная разметка всех пар, тюнинг по test, синтетические промпты.

## 9. Финальный этап — RAG

- Завершена серия `rag_v1` / run `rag_cpu_v1` (CPU): `configs/rag.yaml`, `scripts/{prepare_rag,run_rag,evaluate_rag,run_final_experiment,build_final_materials}.py`.
- Приоритет — CPU, официальный Qwen GGUF Q4_K_M с закреплённой revision; резерв — `notebooks/final_rag_colab.ipynb` (T4 NF4).
- Корпус строго из SFT v2 train: BM25, 3 фрагмента из разных вопросов, источники и лицензии; исключены dev/test по group_id, нормализованному тексту и near-duplicate проверке.
- Base/RAG сравниваются на одном backend с одинаковыми весами, системным промптом и seed по ID. Старые SFT/DPO — историческое сравнение, не чистая абляция CPU RAG.
- Выбор на dev: рост судьи, general drop ≤5 п.п., critical не растёт. Test — после полного dev; подтверждение: primary CI lower >0.5, secondary win rate >0.5. Без полного покрытия итог не объявлять; по test не тюнить.
- Результат: test base 6.582/8, RAG 5.291/8; win rate RAG 0.177 (GPT-4o-mini), 0.241 (Gemini), полное покрытие. На dev выбрана база, гипотеза test не подтверждена. Итоговая модель — база без адаптера и без RAG.
- Материалы окончательные: `reports/final/`. Проверка сохранённых результатов — `scripts/audit_rag_results.py`; сведения о 15 дубликатах general dev/test и других ограничениях отражены в отчёте. Нового тюнинга по test нет.

### 9.1. Срочный гибридный dev-прогон (17.12.2026)

- По прямому запросу пользователя запущен `rag_hybrid_budget_v2` с общим дедлайном 13:23:25 UTC; конфигурация `configs/rag_hybrid_budget.yaml`, runner `scripts/run_hybrid_budget.py`.
- BM25 + BGE-small dense → RRF → MiniLM cross-encoder → relevance gate. Весь train-only корпус сохранён; выборка оценки сокращена до 12 plant_dev + 12 garden_dev по фиксированному хешу, general_dev остаётся 80.
- Контроли и старые абсолютные оценки переиспользуются только после проверки происхождения/совпадения генерации; при пустом контексте допускается точное переиспользование base.
- Это exploratory dev screening, не повторный test и не подтверждение на независимом holdout. При превышении лимита — partial, без объявления выигрыша. Полные результаты v1 и финальные материалы не переписывать автоматически этой малой выборкой.
- Статус/журнал/новая сводка: `results/rag_hybrid_budget_v2/`. Дополнительные модели загружаются по закреплённым revision через `scripts/download_hybrid_models.py`.
- Расширенный dev-прогон для Colab T4: `notebooks/hybrid_rag_t4_dev.ipynb` клонирует репозиторий и запускает `scripts/run_hybrid_colab.py` на полном plant/garden dev и 80 general dev. Base и hybrid генерируются заново на одном NF4 backend, результаты сохраняются в Drive и возобновляются. Это отдельная exploratory серия; CPU ответы не переиспользуются.
