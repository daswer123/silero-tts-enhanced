# Silero TTS Enhanced

**English** | [Русский](README.ru.md)

[![PyPI](https://img.shields.io/pypi/v/silero-tts)](https://pypi.org/project/silero-tts/)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Fast offline speech synthesis over official [Silero TTS](https://github.com/snakers4/silero-models) models — one command in the terminal or three lines in Python, without hand-wiring PyTorch hubs, number spelling, or batch loops.

| | |
|---|---|
| **12 languages out of the box** — `ru`, `en`, `de`, `es`, `fr`, `ua`, `uz`, `tt`, `ba`, `xal`, `indic`, `cyrillic` | **Auto-downloads models** — pulls the latest `models.yml` and `.pt` weights on first run |
| **Smart text cleanup** — spells numbers, fixes punctuation, transliterates mixed scripts | **Single line or whole folder** — CLI works with `--text`, `--input-file`, or `--input-dir` |

---

## Install

```bash
pip install silero-tts
```

> Uses CPU by default. For GPU acceleration, install the CUDA build of `torch` and pass `--device cuda`.

---

## Quick Start

### Command Line

```bash
# Synthesize a phrase
silero-tts --language ru --text "Привет, мир!" --output-file hello.wav

# Same via python -m
python -m silero_tts --language en --text "Hello world!" --output-file hello.wav

# Batch-convert a folder of .txt files
silero-tts --language ru --input-dir ./texts --output-dir ./audio

# Discover models and speakers
silero-tts --list-models
silero-tts --language ru --list-speakers
```

### Python API

```python
from silero_tts import SileroTTS

tts = SileroTTS(model_id="v4_ru", language="ru", speaker="aidar", sample_rate=48000, device="cpu")
tts.tts("Проверка синтеза речи в 2026 году.", "output.wav")
tts.from_file("chapter.txt", "chapter.wav")
```

Switch models, languages, or speakers on the fly:

```python
tts.change_speaker("xenia")
tts.change_sample_rate(24000)
tts.change_language("en")
```

---

## CLI Options

| Flag | Default | Description |
|---|---|---|
| `--language` | — | Language code (`ru`, `en`, `de`, `es`, `fr`, `ua`, …) |
| `--model` | latest | Model ID (e.g. `v4_ru`, `v3_en`) |
| `--speaker` | first | Speaker voice name |
| `--sample-rate` | max | Sample rate supported by the model (`8000`, `24000`, `48000`) |
| `--device` | `cpu` | `cpu`, `cuda`, or `auto` |
| `--text` | — | Direct text to synthesize |
| `--input-file` | — | Path to a UTF-8 `.txt` file |
| `--input-dir` | — | Directory with `.txt` files for batch synthesis |
| `--output-file` | `output.wav` | Output WAV path |
| `--output-dir` | `output` | Output folder for batch mode |
| `--list-models` | — | Print all available models |
| `--list-speakers` | — | Print available speakers for the selected model |
| `--log-level` | `INFO` | Log verbosity (`DEBUG`, `INFO`, `WARNING`, `NONE`) |

---

## License

[MIT](LICENSE) · Based on [snakers4/silero-models](https://github.com/snakers4/silero-models). Inspired by [silero_tts_standalone](https://github.com/S-trace/silero_tts_standalone).
