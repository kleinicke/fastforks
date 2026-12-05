# restoration: swin2sr-x2 kernels, rejected attempt (2026-12-05, RTX 5060 Ti, Linux, fp16 kernels mode)

Gap row (final/table_h_2026-12-04.tsv, 512x512): kernels 720.5 ms (site row), compile 481.7, TRT 547.5. Re-profile
(results/kgap_trt/lineart/prof.py swin2sr-x2 kernels 512 512): 488 ms, about 127 ms of it standalone add / GELU /
copy passes around the Swin MLPs and residuals.

Attempt (proto_gelu.py): MLP fc1 + exact GELU as one `vit_gemm` GEMM with the GELU epilogue. Not usable: vit_gemm
needs the reduction dimension aligned, swin2sr's embedding width C = 180 is not (padding the weights would add a
copy per call and change the kernels' binary contract). Already at compile speed (488 vs 482 ms) and below TRT
(547 ms), so no further work; no code changed.
