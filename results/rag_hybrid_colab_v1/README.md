# Расширенный Colab T4 dev-прогон гибридного RAG

Источник: сохранённые артефакты запуска [`hybrid_rag_t4_dev.ipynb`](../../notebooks/hybrid_rag_t4_dev.ipynb) на Colab T4; [выполненный ноутбук](../hybrid_rag_t4_dev_executed.ipynb). В репозитории оставлены JSON и JSONL из выгрузки, без архива Drive, кэша API-судей и бинарного индекса.

- [`summary.json`](summary.json) — полная сводка: Base 6.392/8, Hybrid 6.380/8; general 64/80 у обоих; dev-скрининг не пройден. Независимого test не было.
- `manifest.json`, `inference_identity.json` — конфигурация и идентификаторы модели/корпуса.
- `input_*.jsonl`, `retrieval_*.jsonl`, `*__base.jsonl`, `*__hybrid.jsonl` — выборки, трассировки, ответы и оценки.
- `pairwise_*.jsonl` — сравнения GPT-4o-mini и Gemini.

[Интерпретация и кейсы в финальном отчёте](../../reports/final/final_report.md#9-следующая-итерация-гибридный-rag-на-colab-t4).
