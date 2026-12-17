# Финальный эксперимент: запуск и сдача

## Состояние

**Эксперимент завершён 17 декабря 2026 в 05:05 UTC. Итог — исходная база без адаптера и без RAG.** На test судья: base 6.58/8, RAG 5.29/8; win rate RAG — 17.7% (GPT-4o-mini) и 24.1% (Gemini). Гипотеза улучшения не подтверждена. Генерации и судьи полные: 796 ответов, 316 абсолютных оценок, 632 попарных вердикта.

После CPU-серии проверен **гибридный RAG на Colab T4**: на полном dev 6,39 → 6,38 по тематическому судье, 80% → 80% на общих задачах, 2 → 2 критические ошибки. Гибрид не заменил базу. Обновлённая презентация включает обе серии и отделяет старый BM25 test от гибридного dev.

Аудит исходной CPU-серии: `results/rag_cpu_v1/audit_final.json`. Проверка не требует новой генерации или API:

```bash
python scripts/audit_rag_results.py
```

CPU, поиск, абсолютный и оба попарных судьи проверены. Финальный Colab T4 вариант подготовлен, но эта серия выполнена на CPU. Сохраняются ограничения: исторические T4 сравнения не являются контролируемым эффектом RAG; test повторный, а в general есть 15 совпадающих вопросов dev/test.

## CPU на этом сервере

Из корня проекта:

```bash
source .venv/bin/activate
python scripts/prepare_rag.py
python scripts/prepare_rag.py --download
python scripts/run_rag.py --out-dir results/rag_cpu_v1
```

Полный цикл (после настройки ключа): `python scripts/run_final_experiment.py --out-dir results/rag_cpu_v1 --pdf`. Он последовательно выполняет dev → оценку → test → оценку → материалы, останавливается при неполном покрытии и возобновляется повторной командой.

Генерации сохраняются после каждого ответа. Повтор команды продолжает пропущенные ID. Не запускайте два процесса записи в одну папку. Изменение модели, данных, настроек или кода требует новой папки; результаты разных backend не смешиваются.

Судья (ключ только в `.env`, переменная `OPENROUTER_API_KEY`; файл игнорируется Git):

```bash
python scripts/evaluate_rag.py --out-dir results/rag_cpu_v1 --split dev --judge
python scripts/run_rag.py --out-dir results/rag_cpu_v1 --split test
python scripts/evaluate_rag.py --out-dir results/rag_cpu_v1 --split test --judge
python scripts/build_final_materials.py --run-dir results/rag_cpu_v1 --pdf
```

Без `--judge` оценщик собирает доступные метрики без API и честно помечает неполное покрытие. Полный эксперимент: 79 тематических + 80 general вопросов на dev, 79 + 160 на test, для двух веток суммарно 796 ответов. Судья: 316 абсолютных + 632 попарных запроса (оба порядка, два судьи), без учёта повторных попыток. Это платные обращения к OpenRouter по текущему тарифу; кэш сокращает повторные расходы. Не менять `configs/rag.yaml` после начала серии и не подбирать настройки по test.

## Демо

```bash
python scripts/run_rag.py --out-dir results/rag_cpu_demo --question 'My Phalaenopsis orchid is in bark in a pot. How can I tell when it needs watering?'
```

В терминале — base и RAG. В `demo_dev__rag.jsonl` — полный ответ, найденные фрагменты, URL, лицензии, время и токены. Один и тот же запрос при повторе пропускается, поскольку ответ уже сохранён. Для повторной живой генерации используйте новую папку. Ответы остаются англоязычными, как в задаче проекта.

## Google Colab T4

Открыть `notebooks/final_rag_colab.ipynb`. Загрузить репозиторий архивом в Drive, распаковать, указать путь. Notebook использует прежний `requirements-colab.txt` и `--backend t4`, сохраняет результаты прямо в Drive. Это независимая серия с базовым NF4-контролем. CPU wheels для Colab не нужны. Test разблокируется только после полной dev-оценки. T4-ветка подготовлена на основе уже проверенного загрузчика проекта; локально CUDA нет, этот путь требуется проверить в Colab.

## Новая машина CPU

Python 3.11, `.venv`, зависимости `requirements-rag.txt`. Если готовый wheel llama-cpp-python несовместим с libc, собрать из исходников штатным C/C++ компилятором, CMake и Ninja:

```bash
CMAKE_ARGS='-DGGML_NATIVE=OFF -DGGML_CUDA=OFF -DGGML_OPENMP=OFF' pip install --no-binary=llama-cpp-python llama-cpp-python==0.3.18
```

Веса: официальный [Qwen/Qwen2.5-3B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe), revision и имя файла в `configs/rag.yaml`; загрузчик фиксирует файл, генератор пишет SHA256. Лицензия модели — Qwen Research, см. model card. Для RAG дополнительных адаптеров нет. Старые SFT/DPO safetensors и ссылка Drive — в отчётах РК1/РК2.

## Презентация и финальные материалы

- `presentation.html`: автономные 10 слайдов, из них по два на РК1 и РК2; стрелки ←/→, кнопка печати.
- `presentation.pdf`: версия для LMS, 10 слайдов.
- `speaker_script_7min.md`: отдельный текст выступления с таймингом.
- [`final_report.md`](final_report.md): финальный отчёт, включая CPU BM25 и расширенный гибридный T4-dev.
- Для обновления PDF: открыть `presentation.html` в браузере → «PDF / Печать» → сохранить PDF с фоновой графикой. `scripts/build_final_materials.py` — сборщик исторической CPU-презентации, он перезаписывает эти файлы; для обновления нового PDF не запускайте его.
- Перед защитой: проверить ссылки на веса, выполнить живое демо, записать резервный скринкаст. JSONL — резерв ответа, но не заменяет требуемую демонстрацию.

## На что смотреть в результатах

`decision_dev.json` выбирает base/RAG; `decision_test.json` сообщает подтверждение и модель проекта. Неполные генерации/судьи запрещают положительный вывод. `summary_*.json` содержит coverage, general по категориям, no_invented_experience, judge, critical, длину, усечения, latency, долю retrieval, оба win rate/CI и связь выигрыша с длиной. Исторические SFT/DPO сравниваются по `results/eval_dpo/summary.md`; CPU Q4 и исторический NF4 нельзя интерпретировать как чистый эффект RAG.

Корпус `data/rag/corpus.jsonl` имеет ссылки и лицензии исходных ответов; цитаты модифицированы разбиением на фрагменты. Для публичного распространения сохраняйте атрибуцию источников и условия CC BY-SA. Повторный старый test — ограничение исследования; не называть его новым нетронутым holdout.
