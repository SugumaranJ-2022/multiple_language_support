from __future__ import annotations

from app.services.nllb_translation_service import chunk_text_sentence_aware, nllb_translation_service
from app.services.output_validation_service import validate_final_english_output
from app.utils.language_registry import WHISPER_TO_NLLB, resolve_nllb_source_code


def test_language_registry_mappings() -> None:
    for whisper_code, nllb_code in WHISPER_TO_NLLB.items():
        res = resolve_nllb_source_code(whisper_code)
        assert res.supported is True
        assert res.nllb_code == nllb_code

    # Regional tag normalization
    ta_in = resolve_nllb_source_code("ta-IN")
    assert ta_in.whisper_code == "ta"
    assert ta_in.nllb_code == "tam_Taml"

    # Script overrides uncertain/en tag when non-Latin script is present
    override = resolve_nllb_source_code("en", text="நான் நாளை வருகிறேன்")
    assert override.whisper_code == "ta"
    assert override.nllb_code == "tam_Taml"
    assert override.inferred_from_script is True

    # Unmapped language safely rejected
    bad = resolve_nllb_source_code("xx_invalid")
    assert bad.supported is False
    assert bad.nllb_code is None


def test_sentence_aware_chunking_and_output_validation() -> None:
    long_text = " ".join(["This is sentence number one."] * 20)
    chunks = chunk_text_sentence_aware(long_text, max_chars=120)
    assert len(chunks) > 1
    assert all(len(c) <= 120 for c in chunks)

    # Reject non-English script remaining in output
    non_en = validate_final_english_output("தமிழ் text", source_text="தமிழ்", source_lang="ta")
    assert non_en.is_valid_english is False
    assert non_en.status == "non_english_script"

    # Reject silently echoed non-English source
    echoed = validate_final_english_output("vanakkam nanba", source_text="vanakkam nanba", source_lang="ta")
    assert echoed.is_valid_english is False
    assert echoed.status == "untranslated"


def test_nllb_english_bypass_and_tamil_translation() -> None:
    en_out = nllb_translation_service.translate_to_english(
        "Hello team, the meeting starts at 10 AM.",
        source_language="en",
    )
    assert en_out.bypassed_nllb is True
    assert en_out.is_valid_english is True
    assert "meeting starts at 10 AM" in en_out.english_text

    ta_out = nllb_translation_service.translate_to_english(
        "நான் நாளை கல்லூரிக்கு செல்வேன்.",
        source_language="ta",
    )
    assert ta_out.bypassed_nllb is False
    assert ta_out.nllb_source_code == "tam_Taml"
    assert ta_out.target_language == "eng_Latn"
    assert ta_out.is_valid_english is True
    assert "college" in ta_out.english_text.lower()
