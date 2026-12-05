# Performance Report

## Test Environment
- **OS**: Windows 11 (`Windows-11-10.0.26300-SP0`)
- **CPU**: 8 logical processors (`CPU_THREADS=4`)
- **GPU**: No CUDA GPU detected (`cuda_available=False`, automatic CPU `int8` mode)
- **Model**: Faster-Whisper `small` (`int8`)

## Measured Timings
- **Cold Cache Load + Warm-Up (Offline)**: `8,512.12 ms` (~8.51s)
- **Warm Inference Latency (Audio Durations 2.91s – 12.55s)**:
  - Shortest clip (`ex03_telugu`, 2.91s): `4,410.24 ms` (RTF `1.516`)
  - Longest clip (`ex11_all_five`, 12.55s): `7,762.37 ms` (RTF `0.619`, offline run `8,886.57 ms` / RTF `0.708`)
  - Hindi+English (`ex07_hindi_english`, 7.54s): `5,285.55 ms` (RTF `0.701`)
  - Tamil+Hindi+English (`ex10_ta_hi_en`, 9.32s): `7,078.18 ms` (RTF `0.759`)
- **Bounded Streaming Memory**: Streaming PCM16 buffer is capped at 5 minutes (`MAX_SESSION_BUFFER_BYTES`), and `MAX_CONCURRENT_INFERENCE=1` prevents CPU thrashing.
