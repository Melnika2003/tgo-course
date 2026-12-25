---
base_model: Qwen/Qwen3-0.6B
library_name: peft
language: ru
datasets:
- mteb/GeoreviewClassification
tags:
- lora
---

# Оценка отзывов от 1 до 5 звёзд

Адаптер LoRA для Qwen3-0.6B обучен на 5 000 русскоязычных отзывах Georeview.
Запуск и разбор ошибок описаны в [отчёте](../../README.md).
Параметры обучения сохранены в [train_config.json](../train_config.json).
