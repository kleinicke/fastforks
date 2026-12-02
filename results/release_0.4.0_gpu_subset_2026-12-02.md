# 0.4.0 GPU golden subset (kernels mode)
- commit: 8a6c3c0cb, date 2026-12-02, GPU RTX 5060 Ti 16 GB
- command: review/run_gpu1.sh equivalent: pytest tests/test_golden.py -k test_gpu (37 ids, ~/.cache/ff_r5_tmp/gpu_pick.txt) under gpulock-low
- result: 37 passed in 629 s (new kernel libs + important nets)
- CPU rest run: 26 failed / 9545 passed / 7036 skipped (3153 s); the 26 are fixed in 8a6c3c0cb and were rerun green.
