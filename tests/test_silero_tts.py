import sys
import types
from unittest.mock import MagicMock

import pytest


def _ensure_stub_modules():
    if "torch" not in sys.modules:
        torch_mod = types.ModuleType("torch")
        torch_mod.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            device_count=lambda: 0,
            synchronize=lambda: None,
        )
        torch_mod.device = lambda *a, **kw: ("device", a)
        torch_mod.set_num_threads = lambda n: None
        sys.modules["torch"] = torch_mod

    if "loguru" not in sys.modules:
        loguru_mod = types.ModuleType("loguru")
        loguru_mod.logger = MagicMock()
        sys.modules["loguru"] = loguru_mod

    if "number2text" not in sys.modules:
        n2t_pkg = types.ModuleType("number2text")
        n2t_mod = types.ModuleType("number2text.number2text")

        class _FakeNumberToText:
            def __init__(self, language):
                self.language = language

            def convert(self, num):
                return f"<{num}>"

        n2t_mod.NumberToText = _FakeNumberToText
        sys.modules["number2text"] = n2t_pkg
        sys.modules["number2text.number2text"] = n2t_mod

    if "yaml" not in sys.modules:
        yaml_mod = types.ModuleType("yaml")
        yaml_mod.safe_load = lambda f: {}
        sys.modules["yaml"] = yaml_mod

    if "requests" not in sys.modules:
        requests_mod = types.ModuleType("requests")
        requests_mod.get = MagicMock()
        sys.modules["requests"] = requests_mod

    if "tqdm" not in sys.modules:
        tqdm_mod = types.ModuleType("tqdm")
        tqdm_mod.tqdm = lambda it, **kw: it
        sys.modules["tqdm"] = tqdm_mod


_ensure_stub_modules()

from silero_tts import SileroTTS  # noqa: E402
from silero_tts.lang_data import lang_data  # noqa: E402


FAKE_MODELS_CONFIG = {
    "tts_models": {
        "ru": {
            "v4_ru": {"latest": {"sample_rate": [8000, 24000, 48000], "package": "https://example.invalid/v4_ru.pt"}},
            "v3_1_ru": {"latest": {"sample_rate": [8000, 24000, 48000], "package": "https://example.invalid/v3_1_ru.pt"}},
        },
        "en": {
            "v3_en": {"latest": {"sample_rate": [8000, 24000, 48000], "package": "https://example.invalid/v3_en.pt"}},
        },
    }
}


def _make_tts(monkeypatch, language="ru", model_id="v4_ru", speakers=None):
    fake_model = MagicMock()
    fake_model.speakers = speakers or (["aidar", "baya", "xenia"] if language == "ru" else ["en_0", "en_1"])

    monkeypatch.setattr(SileroTTS, "load_models_config", lambda self: FAKE_MODELS_CONFIG)
    monkeypatch.setattr(SileroTTS, "init_model", lambda self: fake_model)
    monkeypatch.setattr(SileroTTS, "get_available_languages", staticmethod(lambda: ["ru", "en"]))
    monkeypatch.setattr(
        SileroTTS,
        "get_available_models",
        staticmethod(lambda: {"ru": ["v4_ru", "v3_1_ru"], "en": ["v3_en"]}),
    )
    monkeypatch.setattr(
        SileroTTS,
        "get_latest_model",
        staticmethod(lambda lang: "v4_ru" if lang == "ru" else "v3_en"),
    )

    tts = SileroTTS(model_id=model_id, language=language, sample_rate=48000, device="cpu")
    return tts, fake_model


def test_russian_era_regex_does_not_corrupt_ordinary_text(monkeypatch):
    """Regression test for issue #5: ordinary Russian text like 'на этот вопрос' must stay intact."""
    tts, _ = _make_tts(monkeypatch, language="ru", model_id="v4_ru")

    lines = tts.preprocess_text("на этот вопрос\nна эшафот\nна экзамен")
    assert lines == ["на этот вопрос", "на эшафот", "на экзамен"]


def test_russian_era_abbreviations_still_expand(monkeypatch):
    tts, _ = _make_tts(monkeypatch, language="ru", model_id="v4_ru")

    lines = tts.preprocess_text("Событие в 500 д. н. э. и в 100 н. э.")
    assert "до нашей эры" in lines[0]
    assert "нашей эры" in lines[0]


def test_decimal_pattern_does_not_match_pipe(monkeypatch):
    tts, _ = _make_tts(monkeypatch, language="ru", model_id="v4_ru")
    lines = tts.preprocess_text("1|2")
    assert " и " not in lines[0]


def test_change_language_and_model_do_not_unpack_error(monkeypatch):
    tts, fake_model = _make_tts(monkeypatch, language="ru", model_id="v4_ru")

    fake_en_model = MagicMock()
    fake_en_model.speakers = ["en_0", "en_1"]
    monkeypatch.setattr(SileroTTS, "init_model", lambda self: fake_en_model)

    tts.change_language("en")
    assert tts.language == "en"
    assert tts.model_id == "v3_en"
    assert tts.speaker == "en_0"

    tts.change_model("v3_en")
    assert tts.model_id == "v3_en"


def test_from_file_reads_utf8(monkeypatch, tmp_path):
    tts, _ = _make_tts(monkeypatch, language="ru", model_id="v4_ru")
    captured = {}

    def fake_tts(text, output_path):
        captured["text"] = text
        captured["output_path"] = output_path

    monkeypatch.setattr(tts, "tts", fake_tts)

    src = tmp_path / "input.txt"
    src.write_text("Привет, мир!", encoding="utf-8")
    out = tmp_path / "out.wav"

    tts.from_file(str(src), str(out))
    assert captured["text"] == "Привет, мир!"
    assert captured["output_path"] == str(out)


def test_all_lang_patterns_compile_cleanly():
    import re

    for lang, cfg in lang_data.items():
        for pattern, _ in cfg["patterns"]:
            re.compile(pattern)
