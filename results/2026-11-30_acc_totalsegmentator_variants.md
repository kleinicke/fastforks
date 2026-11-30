# Accuracy rows: TotalSegmentator, the 7 variants without Dice rows (2026-11-30)
Base commit 35baed9de, GPU RTX 5060 Ti, torch 2.14.1+cu130, gpulock-low in a capped unit. Raw: results/raw/acc_r5/totalseg/ (timing + Dice json per variant/tier) and totalseg_dice.txt.
Command per variant/tier: `ours.py totalsegmentator-<variant> portable|kernels` on 8 cases (s0013 s0291 s0440 s0687 s0923 s0933 s1119 s1212), Dice against the ground truth (ref-venvs/totalseg-v3).
Mean Dice portable = kernels to 1e-4 for all: v3-total-3mm 0.8767, v3-total-6mm 0.6925, v3-total-small-3mm 0.8326, total-6mm 0.7100, v3-total-single 0.9542, v3-total 0.9430, v3-total-small 0.9302. No original-runtime tier here (the nnU-Net original is the reference for the already-published total / total-3mm rows only).
