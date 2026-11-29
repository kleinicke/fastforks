# controlnet_aux drop-in: reference vs ours (2026-11-29)

Commit 34b865be0, RTX 5060 Ti, `tools/bench_dropins.py controlnet_aux --impl ref|ours` (reference = controlnet_aux 0.0.10 in a separate site dir). DWposeDetector reference not run: needs mmcv/mmdet/mmpose. OpenPose corr 0.44 compares rendered skeleton images, so it mostly measures drawing differences, not keypoint accuracy (not checked).

| lib | model | ref ms | ours ms | ref peak MiB | ours peak MiB | size | MAE | corr | IoU@0.5 |
|---|---|---|---|---|---|---|---|---|---|
| controlnet_aux | HEDdetector | 33.0 | 6.8 | 636 | 344 | same | 0.006 | 0.998 | 0.979 |
| controlnet_aux | MLSDdetector | 26.0 | 8.3 | 648 | 354 | same | 0.005 | 0.825 | 0.702 |
| controlnet_aux | TEEDdetector | 16.1 | 4.7 | 648 | 310 | same | 0.008 | 0.985 | 0.480 |
| controlnet_aux | AnylineDetector | 351.7 | 20.5 | 1478 | 792 | same | 0.029 | 0.911 | 0.375 |
| controlnet_aux | MidasDetector | 60.9 | 50.8 | 1744 | 1318 | same | 0.139 | 0.898 | 0.771 |
| controlnet_aux | ZoeDetector | 589.1 | 147.5 | 3594 | 2988 | same | 0.047 | 0.984 | 0.952 |
| controlnet_aux | LineartDetector | 25.4 | 8.1 | 3594 | 492 | same | 0.011 | 0.956 | 0.232 |
| controlnet_aux | LineartAnimeDetector | 11.0 | 6.7 | 3594 | 536 | same | 0.009 | 0.953 | 0.319 |
| controlnet_aux | PidiNetDetector | 29.9 | 9.8 | 3596 | 618 | same | 0.003 | 0.999 | 0.987 |
| controlnet_aux | OpenposeDetector | 786.2 | 13.9 | 3868 | 780 | same | 0.020 | 0.442 | 0.151 |
| controlnet_aux | DWposeDetector | NameError: name 'init_detector' is not defined | 13.9 | | | | | | |
