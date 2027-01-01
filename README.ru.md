# Silero TTS Enhanced

[English](README.md) | **Русский**

[![PyPI](https://img.shields.io/pypi/v/silero-tts)](https://pypi.org/project/silero-tts/)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Быстрый офлайн-синтез речи поверх официальных моделей [Silero TTS](https://github.com/snakers4/silero-models) — одной командой в терминале или тремя строчками в Python, без ручной возни с загрузкой весов, проговариванием чисел и пакетными циклами.

| | |
|---|---|
| **12 языков из коробки** — `ru`, `en`, `de`, `es`, `fr`, `ua`, `uz`, `tt`, `ba`, `xal`, `indic`, `cyrillic` | **Автозагрузка моделей** — сам подтягивает свежий `models.yml` и веса `.pt` при первом запуске |
| **Подготовка текста** — переводит числа в слова, чистит пунктуацию, транслитерирует смешанный алфавит | **Фраза, файл или целая папка** — CLI принимает `--text`, `--input-file` и `--input-dir` |

---

## Установка

```bash
pip install silero-tts
```

> По умолчанию работает на CPU. Для ускорения на видеокарте поставь CUDA-сборку `torch` и передавай `--device cuda`.

---

## Быстрый старт

### Из терминала

```bash
# Озвучить фразу
silero-tts --language ru --text "Привет, мир!" --output-file hello.wav

# То же самое через python -m
python -m silero_tts --language ru --text "Привет, мир!" --output-file hello.wav

# Пакетно озвучить папку с .txt файлами
silero-tts --language ru --input-dir ./texts --output-dir ./audio

# Посмотреть доступные модели и голоса
silero-tts --list-models
silero-tts --language ru --list-speakers
```

### Из Python

```python
from silero_tts import SileroTTS

tts = SileroTTS(model_id="v4_ru", language="ru", speaker="aidar", sample_rate=48000, device="cpu")
tts.tts("Проверка синтеза речи в 2026 году.", "output.wav")
tts.from_file("chapter.txt", "chapter.wav")
```

Смена голоса, частоты или языка на лету:

```python
tts.change_speaker("xenia")
tts.change_sample_rate(24000)
tts.change_language("en")
```

---

## Флаги CLI

| Флаг | По умолчанию | Что делает |
|---|---|---|
| `--language` | — | Код языка (`ru`, `en`, `de`, `es`, `fr`, `ua`, …) |
| `--model` | последняя | ID модели (`v4_ru`, `v3_en` и др.) |
| `--speaker` | первый | Имя диктора |
| `--sample-rate` | макс. | Частота дискретизации (`8000`, `24000`, `48000`) |
| `--device` | `cpu` | Устройство: `cpu`, `cuda` или `auto` |
| `--text` | — | Текст для озвучки |
| `--input-file` | — | Путь к UTF-8 `.txt` файлу |
| `--input-dir` | — | Папка с `.txt` файлами для пакетной озвучки |
| `--output-file` | `output.wav` | Куда сохранить WAV |
| `--output-dir` | `output` | Папка для результатов пакетного режима |
| `--list-models` | — | Показать все доступные модели |
| `--list-speakers` | — | Показать голоса выбранной модели |
| `--log-level` | `INFO` | Уровень логов (`DEBUG`, `INFO`, `WARNING`, `NONE`) |

---

## Лицензия

[MIT](LICENSE) · Поверх [snakers4/silero-models](https://github.com/snakers4/silero-models). Вдохновлено [silero_tts_standalone](https://github.com/S-trace/silero_tts_standalone).
