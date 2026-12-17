# Houseplant SFT + DPO (RK1–RK2)

Англоязычный QA по комнатным/горшечным растениям на `Qwen/Qwen2.5-3B-Instruct` с QLoRA на **Colab T4**. Локально готовятся данные и оценки; обучение — в `notebooks/rk1_colab.ipynb` (SFT) и `notebooks/rk2_dpo_colab.ipynb` (DPO).

## Быстрый старт (локально)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # затем OPENROUTER_API_KEY=...

# данные уже собраны в data/processed/; пересборка:
# python scripts/prepare_data.py
# python scripts/apply_spot_denylist.py
# python scripts/build_general_suite.py

pytest -q
python scripts/generate_baseline.py --dry-run
python scripts/run_judge.py --input data/processed/plant_dev.jsonl --limit 1 --dry-run
```

SFT v2 (полный дамп, все ответы, отбор судьёй; разбор — `reports/sft_v2_data.md`):

```bash
.venv-colab/bin/python scripts/build_sft_pool.py   # нужен токенизатор Qwen
python scripts/judge_sft_pool.py --calibrate         # судья отбора на dev
python scripts/judge_sft_pool.py                     # ~$3.3, кэш в data/judge_cache_sft/
python scripts/select_sft_data.py                    # → data/sft_v2/sft_train.jsonl
```

Сырой dump: `data/raw/` (gitignored). SHA1 архива: `718db7040d0b608b1c969d4630d8bb95db87eec5`.

## Colab T4

Один ноутбук `notebooks/rk1_colab.ipynb` (Runtime = GPU T4, Secret `OPENROUTER_API_KEY`, Run all):

1. clone/`git pull`, затем `bash scripts/colab_install.sh` (пины 4.57/trl/peft; без `--force-reinstall`).
2. Pilot: `python scripts/train_qlora.py --pilot` (save/reload + 1 generation).
3. S2: `python scripts/train_qlora.py` на `data/sft_v2/sft_train.jsonl` → копия адаптера в `MyDrive/rk1_houseplant/s2_sft_v2`; если адаптер там уже есть, обучение пропускается.
4. `scripts/run_eval_pipeline.py`: base vs adapter на `plant_*`, `garden_*`, `general_*` одинаковыми decoding settings, результаты в `MyDrive/rk1_houseplant/eval_s2` (возобновляемо).
5. Чекпоинт: судья по plant_dev ∪ garden_dev не хуже базы **и** general_dev не падает больше чем на **5 п.п.**

Не ставьте голый `pip install -U transformers trl peft` — ломает API и даёт `HybridCache` ImportError (peft 0.17 × transformers 5).

Локальная проверка пинов (Python ≥3.10):

```bash
python3.12 -m venv .venv-colab && source .venv-colab/bin/activate
pip install -r requirements-colab.txt pytest
python scripts/smoke_colab_stack.py
pytest -q
```

Веса и большие артефакты в git не кладём — ссылка на Drive/HF в отчёте.

## Результаты РК1

Отчёт: `reports/rk1_report.md`. Сводка метрик, генерации, оценки судьи, лог: `results/eval_s1/` (`summary.md`), графики: `reports/plots/`. Выполненные ноутбуки T4: `results/*.ipynb`.

SFT v2 (данные, отобранные судьёй; часть III отчёта): сводка и генерации — `results/eval_s2/`, графики — `reports/plots_s2/`. Итог тот же: ни один чекпоинт не прошёл правило, выбрана база.

LoRA-адаптер S1 (safetensors, + checkpoint-50/93) и копия результатов оценки: [Google Drive: rk1_houseplant](https://drive.google.com/drive/folders/1g7BVgQWBTlDQSJo2VaVZyYB7fwkrT-6c?usp=sharing).

Воспроизвести оценку РК1 без обучения: коммит `efbe34a`, папка адаптера в `MyDrive/rk1_houseplant/s1_plant_qlora`, `notebooks/rk1_eval_overnight.ipynb` в Colab (T4), Secret `OPENROUTER_API_KEY`, Run all.

## РК2: DPO поверх SFT

DPO на парах предпочтений, собранных из ответов самой SFT-модели S2 (`s2_sft_v2`). Эталон DPO — тот же SFT-адаптер (второй замороженный адаптер PEFT), а не база. Все параметры, правило выбора прогона и гипотеза зафиксированы в `configs/dpo.yaml`.

Конвейер:

1. `scripts/build_dpo_prompts.py` (локально, уже выполнен) → `data/dpo/prompts.jsonl`: 600 вопросов Gardening SE вне SFT-train и вне dev/test (300 комнатных, 300 садовых).
2. `scripts/generate_candidates.py` → SFT отвечает k=4 раза (T=0.8, top_p=0.95, ≤512 токенов).
3. `scripts/judge_candidates.py` → Haiku 5.5 оценивает каждый ответ по рубрике 0–8 с флагом critical (другое семейство, чем судья оценки).
4. `scripts/build_preference_pairs.py` → chosen = лучший допустимый ответ (не critical, не обрезан, без зацикливания и выдуманного опыта, ≥4), rejected = худший, разрыв ≥2; пара остаётся, только если тот же судья выбирает chosen в обоих порядках. Формат TRL: `prompt` / `chosen` / `rejected` (списки сообщений), `datasets.load_dataset("json", ...)`.
5. `scripts/train_dpo.py` → три прогона: beta 0.1 × LR 5e-6 / 2e-5 и beta 0.3 × LR 2e-5; кривые — `scripts/plot_dpo_curves.py`.
6. `scripts/run_dpo_eval.py` → base и SFT переиспользуются из `results/eval_s2` (скрипт сверяет конфиги), DPO-прогоны на dev, выбор, test, попарные сравнения DPO против SFT и базы в обоих порядках двумя судьями (`gpt-4o-mini`, `gemini-3.1-flash-lite`), win rate с bootstrap 95% CI и sign test.
7. `scripts/analyze_dpo.py` → переходы по вопросам (исправленные и новые critical, зацикливания, выдуманный опыт), связь победы с длиной, примеры ответов и пар для отчёта.

Запуск в Colab: `notebooks/rk2_dpo_colab.ipynb` (T4, Secret `OPENROUTER_API_KEY`, Run all). Нужен адаптер S2 в `MyDrive/rk1_houseplant/s2_sft_v2`. Всё пишется в `MyDrive/rk1_houseplant/rk2_dpo` и возобновляется. В конце ноутбук собирает `rk2_results.zip` без весов и кэшей: `data/` → `data/dpo/`, `eval/` → `results/eval_dpo/`.

Результаты: отчёт `reports/rk2_report.md`, графики `reports/plots_rk2/`, выполненный ноутбук `results/rk2_dpo_colab.ipynb`. Итог: 199 пар, DPO практически не отличается от SFT (win rate на test 0.513 [0.449, 0.582]), модель проекта — база.

Локальный smoke всего конвейера (Qwen 0.5B на CPU, реальные судьи) — с отдельными конфигами в `runs/` и флагом `--allow-config-mismatch` у `run_dpo_eval.py`. Калибровка попарных судей на base vs S2 (dev): `scripts/pairwise_compare.py`, результаты — `results/rk2_calibration/`.

## Что уже в репозитории

| Артефакт | Путь |
|---|---|
| Манифест | `AGENTS.md` |
| Plant splits | `data/processed/plant_{train,dev,test}.jsonl` |
| General suite | `data/processed/general_{dev,test}.jsonl` |
| Автопроверка | `src/eval/checkers.py` + `tests/test_checkers.py` |
| Judge | `src/eval/openrouter_judge.py`, `configs/judge.yaml` |
| Train | `src/train/sft_qlora.py`, `scripts/train_qlora.py` |
| DPO: конфиг, промпты | `configs/dpo.yaml`, `data/dpo/prompts.jsonl` |
| DPO: пары, судьи | `src/data/preference.py`, `src/eval/pairwise_judge.py` |
| DPO: обучение | `src/train/dpo_qlora.py`, `scripts/train_dpo.py` |
| Журнал | `reports/experiment_log.md` |

## Лицензии данных

Посты Gardening Stack Exchange — CC BY-SA (версии в метаданных постов). Сохраняйте атрибуцию из `data/manifests/plant_metadata.jsonl`.

## Финальный этап: RAG

Проверены две версии RAG на Qwen2.5-3B-Instruct. BM25 на CPU GGUF уступил базе на test: **5.29 против 6.58/8**. Гибрид на Colab T4 NF4 показал качество примерно на уровне базы на dev: **6.38 против 6.39/8**, общая точность **80%** у обоих. Независимый test гибрида не проводился. **Модель проекта — исходная база без адаптера и без retrieval.**

- [Финальный отчёт](reports/final/final_report.md)
- [Презентация PDF](reports/final/presentation.pdf) · [HTML](reports/final/presentation.html) · [текст выступления](reports/final/speaker_script_7min.md)
- [Инструкция запуска, демо и сдачи](reports/final/README.md)
- [Резервный Colab-ноутбук для BM25](notebooks/final_rag_colab.ipynb)
- Конфигурация: `configs/rag.yaml`; корпус и аудит: `data/rag/`.

### Срочная проверка гибридного поиска

`rag_hybrid_budget_v2`: BM25 + BGE-small + RRF + MiniLM reranker, отдельная фиксированная dev-выборка 24 тематических вопроса и 80 general. Готовые контроли переиспользованы. Прогон ограничен сроком, результаты сохраняются отдельно и не являются независимой test-проверкой.

[Протокол и статус запуска](results/rag_hybrid_budget_v2/README.md) · `results/rag_hybrid_budget_v2/status.json` · `run.log` · после оценки `summary.json` и `report.md`.

### Расширенный гибридный dev-прогон в Colab

[Сводка](results/rag_hybrid_colab_v1/summary.json) · [ответы, трассировки поиска и оценки](results/rag_hybrid_colab_v1/) · [выполненный ноутбук](results/hybrid_rag_t4_dev_executed.ipynb).

[Откройте notebook](notebooks/hybrid_rag_t4_dev.ipynb) с T4 GPU. Он сам клонирует этот репозиторий, скачивает закреплённые ONNX-модели поиска и запускает новое парное сравнение base/hybrid на 39 plant, 40 garden и 80 general dev задачах. Добавьте `OPENROUTER_API_KEY` в Colab Secrets; результаты сохраняются в Google Drive и допускают продолжение после перезапуска. Веса Qwen и ONNX-модели скачиваются при первом запуске. Это отдельная серия на NF4: её ответы не смешиваются с CPU GGUF результатами.
