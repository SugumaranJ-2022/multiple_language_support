from __future__ import annotations

import re
import sys
import threading
import types
from dataclasses import dataclass
from pathlib import Path

from app.core.config import settings
from app.core.logging import logger

INDICTRANS2_LANG_CODES = {
    "en": "eng_Latn",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "kn": "kan_Knda",
    "ml": "mal_Mlym",
    "hi": "hin_Deva",
}

TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
TELUGU_RE = re.compile(r"[\u0C00-\u0C7F]")
KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")
MALAYALAM_RE = re.compile(r"[\u0D00-\u0D7F]")
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")


@dataclass
class FallbackTranslationResult:
    available: bool
    translated_text: str | None
    source_language_id: str | None
    reason: str | None = None


def has_native_indic_script(text: str, lang_code: str) -> bool:
    """Return True when text contains Unicode characters matching the expected Indic script."""
    if lang_code == "ta":
        return bool(TAMIL_RE.search(text))
    if lang_code == "te":
        return bool(TELUGU_RE.search(text))
    if lang_code == "kn":
        return bool(KANNADA_RE.search(text))
    if lang_code == "ml":
        return bool(MALAYALAM_RE.search(text))
    if lang_code == "hi":
        return bool(DEVANAGARI_RE.search(text))
    return False


def infer_lang_code_from_script(text: str, hint: str | None = None) -> str:
    if TAMIL_RE.search(text):
        return "ta"
    if TELUGU_RE.search(text):
        return "te"
    if KANNADA_RE.search(text):
        return "kn"
    if MALAYALAM_RE.search(text):
        return "ml"
    if DEVANAGARI_RE.search(text):
        return "hi"
    if hint and hint in INDICTRANS2_LANG_CODES:
        return hint
    return "ta"


class FallbackTranslator:
    """Lazy-loaded local IndicTrans2 (primary) + NLLB-200 (fallback) Indic-to-English translator."""

    MODEL_ID = "facebook/nllb-200-distilled-600M"
    INDICTRANS2_MODEL_ID = "ai4bharat/indictrans2-indic-en-dist-200M"

    def __init__(self) -> None:
        self._available: bool | None = None
        self._model = None
        self._ct2_translator = None
        self._tokenizer = None
        self._fast_tokenizer = None
        self._it2_model = None
        self._it2_tokenizer = None
        self._it2_normalizer_factory = None
        self._it2_failed: bool = False
        self._lock = threading.Lock()

    def is_available(self) -> bool:
        if self._available is None:
            ct2_dir = settings.model_cache_path / "nllb-200-int8"
            if (ct2_dir / "model.bin").exists() and (ct2_dir / "tokenizer.json").exists():
                try:
                    import ctranslate2  # noqa: F401
                    from tokenizers import Tokenizer  # noqa: F401
                    self._available = True
                    return self._available
                except ImportError:
                    pass
            try:
                import sentencepiece  # noqa: F401
                import torch  # noqa: F401
                import transformers  # noqa: F401
                self._available = True
            except ImportError:
                self._available = False
        return self._available

    def is_loaded(self) -> bool:
        return (self._ct2_translator is not None or self._model is not None) and (
            self._fast_tokenizer is not None or self._tokenizer is not None
        )

    def _resolve_indictrans2_path(self) -> Path | None:
        base = settings.model_cache_path / "indictrans2" / "models--ai4bharat--indictrans2-indic-en-dist-200M" / "snapshots"
        if not base.exists():
            return None
        snaps = [p for p in base.iterdir() if p.is_dir()]
        return snaps[0] if snaps else None

    def _ensure_indictrans2_loaded(self) -> bool:
        if self._it2_model is not None and self._it2_tokenizer is not None:
            return True
        if self._it2_failed:
            return False
        snap_dir = self._resolve_indictrans2_path()
        if snap_dir is None:
            self._it2_failed = True
            return False
        with self._lock:
            if self._it2_model is not None and self._it2_tokenizer is not None:
                return True
            if self._it2_failed:
                return False
            try:
                from indicnlp.normalize.indic_normalize import IndicNormalizerFactory
                from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer, PreTrainedTokenizer
                from transformers.dynamic_module_utils import get_class_from_dynamic_module

                if "transformers.onnx" not in sys.modules:
                    onnx_mod = types.ModuleType("transformers.onnx")
                    onnx_mod.__path__ = []
                    onnx_mod.OnnxConfig = object  # type: ignore[attr-defined]
                    onnx_mod.OnnxSeq2SeqConfigWithPast = object  # type: ignore[attr-defined]
                    onnx_utils = types.ModuleType("transformers.onnx.utils")
                    onnx_utils.compute_effective_axis_dimension = lambda *a, **kw: 0  # type: ignore[attr-defined]
                    sys.modules["transformers.onnx"] = onnx_mod
                    sys.modules["transformers.onnx.utils"] = onnx_utils

                if not getattr(PreTrainedTokenizer, "_it2_patched", False):
                    orig_setattr = PreTrainedTokenizer.__setattr__

                    def _safe_setattr(tok_self, name, value):
                        if name in ("unk_token", "pad_token", "eos_token", "bos_token") and not hasattr(
                            tok_self, "_special_tokens_map"
                        ):
                            object.__setattr__(tok_self, "_special_tokens_map", {})
                        return orig_setattr(tok_self, name, value)

                    PreTrainedTokenizer.__setattr__ = _safe_setattr  # type: ignore[method-assign]
                    PreTrainedTokenizer._it2_patched = True  # type: ignore[attr-defined]

                logger.info(f"Loading local IndicTrans2 model ({self.INDICTRANS2_MODEL_ID})...")
                model_path = str(snap_dir)
                self._it2_tokenizer = AutoTokenizer.from_pretrained(
                    model_path, trust_remote_code=True, local_files_only=True
                )
                cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
                cls = get_class_from_dynamic_module(
                    cfg.auto_map["AutoModelForSeq2SeqLM"], model_path, local_files_only=True
                )
                if not getattr(cls, "_it2_patched", False):
                    cls._tie_or_clone_weights = lambda m_self, a, b: setattr(a, "weight", b.weight)
                    orig_tie = cls.tie_weights
                    cls.tie_weights = lambda m_self, *a, **kw: orig_tie(m_self)
                    cls._it2_patched = True

                self._it2_model = AutoModelForSeq2SeqLM.from_pretrained(
                    model_path, trust_remote_code=True, local_files_only=True
                )
                self._it2_model.eval()
                self._it2_normalizer_factory = IndicNormalizerFactory()
                logger.info("Local IndicTrans2 model ready.")
                return True
            except Exception as exc:
                logger.warning(f"IndicTrans2 load failed ({exc}); falling back to NLLB-200.")
                self._it2_failed = True
                return False

    def _translate_with_indictrans2(self, sentences: list[str], default_lang: str) -> str:
        import torch
        from indicnlp.tokenize import indic_tokenize
        from indicnlp.transliterate.unicode_transliterate import UnicodeIndicTransliterator

        assert self._it2_tokenizer is not None and self._it2_model is not None and self._it2_normalizer_factory is not None
        preproc: list[str] = []
        for sent in sentences:
            lang = infer_lang_code_from_script(sent, hint=default_lang)
            tag = INDICTRANS2_LANG_CODES.get(lang, "tam_Taml")
            normalizer = self._it2_normalizer_factory.get_normalizer(lang)
            norm = normalizer.normalize(sent)
            toks = " ".join(indic_tokenize.trivial_tokenize(norm, lang))
            deva = toks if lang == "hi" else UnicodeIndicTransliterator.transliterate(toks, lang, "hi")
            preproc.append(f"{tag} eng_Latn {deva}")

        batch = self._it2_tokenizer(preproc, padding=True, truncation=True, max_length=256, return_tensors="pt")
        with torch.no_grad():
            gen = self._it2_model.generate(
                **batch,
                max_new_tokens=256,
                num_beams=settings.NLLB_BEAM_SIZE,
                use_cache=False,
            )
        decoded = self._it2_tokenizer.batch_decode(gen, skip_special_tokens=True)
        joined = " ".join(part.strip() for part in decoded if part.strip()).strip()
        # Fix occasional IndicTrans2 contraction doubling (e.g., "I'I'm" -> "I'm")
        return re.sub(r"\b([A-Za-z]+)'\1'([A-Za-z]+)\b", r"\1'\2", joined)

    def _ensure_loaded(self) -> None:
        if self.is_loaded():
            return
        with self._lock:
            if self.is_loaded():
                return

            cache_dir = str(settings.model_cache_path / "nllb")
            ct2_dir = settings.model_cache_path / "nllb-200-int8"
            if (ct2_dir / "model.bin").exists():
                import ctranslate2

                logger.info(f"Loading permanent INT8 CTranslate2 NLLB-200 ({ct2_dir})...")
                if (ct2_dir / "tokenizer.json").exists():
                    from tokenizers import Tokenizer

                    self._fast_tokenizer = Tokenizer.from_file(str(ct2_dir / "tokenizer.json"))
                else:
                    from transformers import AutoTokenizer

                    self._tokenizer = AutoTokenizer.from_pretrained(
                        self.MODEL_ID,
                        cache_dir=cache_dir,
                        local_files_only=True,
                    )
                self._ct2_translator = ctranslate2.Translator(
                    str(ct2_dir),
                    device="cpu",
                    compute_type="int8",
                    intra_threads=settings.NLLB_THREADS,
                )
                logger.info("Local CTranslate2 INT8 NLLB-200 model ready.")
                return

            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            logger.info(f"Loading local NLLB-200 fallback model ({self.MODEL_ID})...")
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.MODEL_ID,
                cache_dir=cache_dir,
                local_files_only=settings.MODEL_OFFLINE_MODE,
            )
            self._model = AutoModelForSeq2SeqLM.from_pretrained(
                self.MODEL_ID,
                cache_dir=cache_dir,
                local_files_only=settings.MODEL_OFFLINE_MODE,
            )
            self._model.eval()
            try:
                import torch

                if not torch.cuda.is_available():
                    self._model = torch.ao.quantization.quantize_dynamic(
                        self._model, {torch.nn.Linear}, dtype=torch.qint8
                    )
                    logger.info("Local NLLB-200 model quantized to dynamic INT8 (qint8) for CPU.")
            except Exception as q_exc:
                logger.warning(f"NLLB-200 dynamic INT8 quantization skipped ({q_exc}); using FP32.")
            logger.info("Local NLLB-200 fallback model ready.")

    def translate_text(
        self,
        text: str,
        source_lang_code: str = "auto",
        target_lang_code: str = "en",
    ) -> FallbackTranslationResult:
        """Translate text between any supported pair (en, ta, te, ml, kn, hi) locally."""
        stripped = (text or "").strip()
        if not stripped:
            return FallbackTranslationResult(False, None, None, "Empty source text.")

        tgt_code = target_lang_code.split("-")[0].lower()
        if tgt_code not in INDICTRANS2_LANG_CODES:
            return FallbackTranslationResult(False, None, None, f"Unsupported target language: {target_lang_code}")

        src_hint = source_lang_code.split("-")[0].lower() if source_lang_code != "auto" else "auto"
        if src_hint in INDICTRANS2_LANG_CODES:
            # If Latin text is explicitly marked English, or Indic script matches, use it;
            # otherwise infer from Unicode script.
            if src_hint == "en" and not any(
                rx.search(stripped) for rx in (TAMIL_RE, TELUGU_RE, KANNADA_RE, MALAYALAM_RE, DEVANAGARI_RE)
            ):
                resolved_src = "en"
            else:
                resolved_src = infer_lang_code_from_script(stripped, hint=src_hint)
        else:
            resolved_src = (
                "en"
                if not any(rx.search(stripped) for rx in (TAMIL_RE, TELUGU_RE, KANNADA_RE, MALAYALAM_RE, DEVANAGARI_RE))
                else infer_lang_code_from_script(stripped, hint="ta")
            )

        nllb_src = INDICTRANS2_LANG_CODES[resolved_src]
        nllb_tgt = INDICTRANS2_LANG_CODES[tgt_code]

        if resolved_src == tgt_code:
            return FallbackTranslationResult(True, stripped, nllb_src, None)

        if not self.is_available():
            return FallbackTranslationResult(
                available=False,
                translated_text=None,
                source_language_id=nllb_src,
                reason="Optional translation dependencies (torch/transformers/sentencepiece) are not installed.",
            )

        try:
            sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(stripped) if s.strip()]
            if not sentences:
                sentences = [stripped]

            # Use local NLLB-200 directly for all 30 pairs (handles unpunctuated spoken Indic & proper nouns reliably);
            # fall back to IndicTrans2 only if NLLB-200 fails to load.
            try:
                self._ensure_loaded()
            except Exception as nllb_exc:
                if tgt_code == "en" and resolved_src != "en" and self._ensure_indictrans2_loaded():
                    translated = self._translate_with_indictrans2(sentences, resolved_src)
                    if translated:
                        return FallbackTranslationResult(
                            available=True,
                            translated_text=translated,
                            source_language_id=nllb_src,
                        )
                raise nllb_exc
            assert (self._fast_tokenizer is not None or self._tokenizer is not None) and (
                self._ct2_translator is not None or self._model is not None
            )

            if self._ct2_translator is not None:
                parts: list[str] = []
                for s in sentences:
                    sl = (
                        "en"
                        if not any(rx.search(s) for rx in (TAMIL_RE, TELUGU_RE, KANNADA_RE, MALAYALAM_RE, DEVANAGARI_RE))
                        else infer_lang_code_from_script(s, hint=resolved_src)
                    )
                    if sl == tgt_code:
                        parts.append(s)
                        continue
                    lang_tok = INDICTRANS2_LANG_CODES.get(sl, nllb_src)
                    if self._fast_tokenizer is not None:
                        enc = self._fast_tokenizer.encode(s, add_special_tokens=False)
                        src_tokens = [lang_tok] + enc.tokens[:510] + ["</s>"]
                    else:
                        assert self._tokenizer is not None
                        self._tokenizer.src_lang = lang_tok
                        src_tokens = self._tokenizer.convert_ids_to_tokens(
                            self._tokenizer.encode(s, truncation=True, max_length=512)
                        )
                    out = self._ct2_translator.translate_batch(
                        [src_tokens],
                        target_prefix=[[nllb_tgt]],
                        beam_size=settings.NLLB_BEAM_SIZE,
                        max_decoding_length=256,
                    )
                    hyp = out[0].hypotheses[0]
                    if hyp and hyp[0] == nllb_tgt:
                        hyp = hyp[1:]
                    if self._fast_tokenizer is not None:
                        ids = [
                            self._fast_tokenizer.token_to_id(t)
                            for t in hyp
                            if self._fast_tokenizer.token_to_id(t) is not None
                        ]
                        parts.append(self._fast_tokenizer.decode(ids, skip_special_tokens=True).strip())
                    else:
                        assert self._tokenizer is not None
                        parts.append(
                            self._tokenizer.decode(
                                self._tokenizer.convert_tokens_to_ids(hyp), skip_special_tokens=True
                            ).strip()
                        )
                translated = " ".join(p for p in parts if p).strip()
                return FallbackTranslationResult(
                    available=True,
                    translated_text=translated,
                    source_language_id=nllb_src,
                )

            import torch

            tgt_token_id = self._tokenizer.convert_tokens_to_ids(nllb_tgt)
            if len(sentences) == 1:
                self._tokenizer.src_lang = nllb_src
                inputs = self._tokenizer(sentences[0], return_tensors="pt", truncation=True, max_length=512)
                with torch.no_grad():
                    generated_tokens = self._model.generate(
                        **inputs,
                        forced_bos_token_id=tgt_token_id,
                        max_new_tokens=256,
                        num_beams=settings.NLLB_BEAM_SIZE,
                    )
                translated = self._tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0].strip()
            else:
                sent_langs = [
                    "en"
                    if not any(rx.search(s) for rx in (TAMIL_RE, TELUGU_RE, KANNADA_RE, MALAYALAM_RE, DEVANAGARI_RE))
                    else infer_lang_code_from_script(s, hint=resolved_src)
                    for s in sentences
                ]
                if len(set(sent_langs)) == 1:
                    self._tokenizer.src_lang = INDICTRANS2_LANG_CODES.get(sent_langs[0], nllb_src)
                    inputs = self._tokenizer(
                        sentences, return_tensors="pt", padding=True, truncation=True, max_length=512
                    )
                    with torch.no_grad():
                        generated_tokens = self._model.generate(
                            **inputs,
                            forced_bos_token_id=tgt_token_id,
                            max_new_tokens=256,
                            num_beams=settings.NLLB_BEAM_SIZE,
                        )
                    decoded = self._tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
                    translated = " ".join(part.strip() for part in decoded if part.strip()).strip()
                else:
                    parts: list[str] = []
                    for s, sl in zip(sentences, sent_langs):
                        if sl == tgt_code:
                            parts.append(s)
                            continue
                        self._tokenizer.src_lang = INDICTRANS2_LANG_CODES.get(sl, nllb_src)
                        inputs = self._tokenizer(s, return_tensors="pt", truncation=True, max_length=512)
                        with torch.no_grad():
                            generated_tokens = self._model.generate(
                                **inputs,
                                forced_bos_token_id=tgt_token_id,
                                max_new_tokens=256,
                                num_beams=settings.NLLB_BEAM_SIZE,
                            )
                        parts.append(self._tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0].strip())
                    translated = " ".join(p for p in parts if p).strip()

            return FallbackTranslationResult(
                available=True,
                translated_text=translated,
                source_language_id=nllb_src,
            )
        except Exception as exc:
            logger.warning(f"Translation ({resolved_src}->{tgt_code}) failed: {exc}")
            return FallbackTranslationResult(
                available=False,
                translated_text=None,
                source_language_id=nllb_src,
                reason=str(exc),
            )

    def translate_to_english(self, text: str, source_lang_code: str = "auto") -> FallbackTranslationResult:
        """Translate Indic source-script text to English locally using IndicTrans2 or NLLB-200."""
        return self.translate_text(text=text, source_lang_code=source_lang_code, target_lang_code="en")


fallback_translator = FallbackTranslator()
