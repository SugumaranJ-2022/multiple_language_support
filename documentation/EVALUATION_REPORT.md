# Multilingual AI Accuracy Evaluation Report

**Model Evaluated:** Faster-Whisper `small` (`Systran/faster-whisper-small`)
**Device & Compute Type:** CPU (`int8`, 4 threads, `beam_size=5`, `vad_filter=True`)
**Evaluation Script:** `evaluation/evaluate_multilingual.py`
**Raw Results File:** `evaluation/results.json`

## Measured Results (12 Smoke-Test Scenarios)

| ID | Category | Duration (s) | Latency (ms) | RTF | Detected Lang | Status | Observed English Output |
|---|---|---:|---:|---:|---|---|---|
| `ex01_english` | English | 4.81 | 5316.03 | 1.105 | `en` | `completed` | Hello everyone, today I am going to explain my project. |
| `ex02_tamil` | Tamil | 5.46 | 4720.23 | 0.865 | `ta` | `completed` | My name is Sukumaran. I am a manpurul vuruvakunar. |
| `ex03_telugu` | Telugu | 2.91 | 4410.24 | 1.516 | `te` | `completed` | I will go to college tomorrow. |
| `ex04_malayalam` | Malayalam | 3.23 | 5262.59 | 1.629 | `ml` | `completed` | I am starting a new project today. |
| `ex05_hindi` | Hindi | 3.54 | 5712.08 | 1.614 | `hi` | `completed` | I have to complete my project today. |
| `ex06_tamil_english` | Tamil + English | 5.02 | 5521.17 | 1.100 | `ta` | `completed` | For what? Tomorrow morning interview. For what? |
| `ex07_hindi_english` | Hindi + English | 7.54 | 5285.55 | 0.701 | `hi` | `completed` | I have to go to the office today, but the meeting has been cancelled. |
| `ex08_telugu_english` | Telugu + English | 4.81 | 17967.04 | 3.735 | `te` | `partial_warning` | Chai Ali. |
| `ex09_malayalam_english` | Malayalam + English | 3.99 | 7861.87 | 1.970 | `ml` | `completed` | I have a meeting tomorrow. |
| `ex10_ta_hi_en` | Tamil + Hindi + English | 9.32 | 7078.18 | 0.759 | `hi` | `completed` | I have completed the project. But I don't have time. |
| `ex11_all_five` | All Five Languages | 12.55 | 7762.37 | 0.619 | `ta` | `completed` | Hello everyone. Today I am going to talk about a project. This is very useful. This is very good. I like it. |
| `ex12_silence` | Silence | 2.00 | 0.00 | 0.000 | `unknown` | `no_speech` | *(empty — zero hallucination)* |

## Key Observations
1. **Strong Single-Language & Continuous Code-Switching**: English, Telugu, Malayalam, Hindi, Hindi+English, Malayalam+English, Tamil+Hindi+English, and the 5-language continuous clip (`ex11_all_five`) preserved the core semantic meaning in English.
2. **Hallucination Prevention**: `ex12_silence` produced empty output with `status=no_speech`.
3. **Discovered Limitations on `small`**: Isolated 1-word TTS splices (`ex06_tamil_english`, `ex08_telugu_english`) and rare compound Tamil nouns (`ex02_tamil`: *"மென்பொருள் உருவாக்குநர்"*) can cause misrecognition or partial transliteration on Whisper `small`. Users needing higher accuracy on dense Indic code-switching can select Whisper `medium` or `large-v3` in Settings.
4. **400-Sample Benchmark Note**: The 12-sample automated smoke evaluation above is verified; the full 400-sample human-recorded dataset recommended for extended academic benchmarking is marked as pending real speaker recordings.
