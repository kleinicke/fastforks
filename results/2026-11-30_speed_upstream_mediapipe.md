# MediaPipe face / hand: upstream memory (2026-11-30)
The original (pip mediapipe 1.2.3) has no CUDA build: it runs on the CPU, so its memory is the process peak RSS above idle (`peak_rss_mb`, rows of results/2026-11-28_nm9_mediapipe_face.md and the hand equivalent). `tools/gen_docs.py --gaps` now counts `peak_rss_mb` as the upstream peak memory of such CPU-only originals. No new measurement.
