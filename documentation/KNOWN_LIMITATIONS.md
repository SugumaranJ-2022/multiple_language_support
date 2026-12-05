# Known Limitations

1. **Rapid Intra-Sentence Code-Switching with Smaller Models**: Whisper `small` on CPU (`int8`) achieves strong semantic translation on single-language and sentence-level code-switching, but may occasionally transliterate rare compound Indic nouns or struggle when 3+ languages are switched mid-phrase. Upgrading to `medium` or `large-v3` improves accuracy at the cost of higher RAM and latency.
2. **Optional IndicTrans2 Fallback**: The modular `FallbackTranslator` interface is implemented, but `torch`/`transformers` and IndicTrans2 weights are not bundled by default to keep installation lightweight for standard 8 GB RAM laptops.
3. **Word-Level Timestamps**: Subtitle exports (`SRT`, `VTT`) use real speech-segment timestamps rather than fabricated word-level timestamps.
4. **Browser AudioWorklet Context**: Live streaming requires a secure context (`localhost` or `https://`).
