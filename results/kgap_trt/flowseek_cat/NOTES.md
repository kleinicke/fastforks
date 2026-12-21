# flowseek-t kernels: refine-block input built in fp16, one channels-last buffer (LOG 199)

Base 3d9156403 (code uncommitted at measurement), RTX 5060 Ti, torch 2.14.1+cu130, 2026-12-06.

## Why

Under autocast `torch.cat` promotes to the widest input. The motion encoder appends the fp32 flow, so in each of
the 4 iterations:

- the motion features `[B, 256, h, w]` are fp32;
- `inp = cat([context, motion])` is fp32;
- both refine blocks build `cat([net, inp])` as a 768-channel fp32 map;
- `_refine_fused` then casts it to fp16 and makes it channels-last.

The profile `../flowseek_next/prof_1080.log` shows cat at 8.3 ms (40x) and the block input copy_ at 3.0 ms (8x).

## Change (Kernels only, every card)

`_update_half` overrides `BasicUpdateBlock.forward`:

- The encoder gets `flow.half()`. `convf1` casts the flow to fp16 under autocast anyway, so the motion features
  come out fp16.
- One fp16 channels-last buffer `[B, 768, h, w]` holds [hidden | context | motion]. Context and motion are copied
  in once per iteration; each refine block copies only its 256 hidden channels in.
- Every consumer of the 768-channel input (the depthwise conv, the residual in `_refine_fused`) rounds it to fp16
  first, so the outputs are the same bit for bit.
- Portable is unchanged. Its residual add runs in fp32 there.

## A/B whole call (`ab.py`, one model per process)

- Protocol: first call, 3 warm-ups, peak reset, median of 3 x median of 5. Rows are in `ab.jsonl`.
- Before is a worktree of 3d9156403 (`SRC=`).
- "card" = the card's libraries. "all gates" = + fvm_conv, cutlass_conv, fastbb (LOG 196-198, gated).

| path, input | before ms | after ms | gain | peak over resident MiB (both) |
|---|---|---|---|---|
| card 1080x1920 | 149.142 | 142.168 | -4.7 % | 633.4 |
| card 720x1280 | 68.507 | 65.811 | -3.9 % | 300.4 |
| all gates 1080x1920 | 133.594 | 126.819 | -5.1 % | 603.9 |
| all gates 720x1280 | 61.739 | 59.063 | -4.3 % | 270.2 |

- Outputs are bit-equal to before (`torch.equal`) on the bench input and 2 random pairs, for all 4 rows.
- First call is unchanged or faster (0.48 -> 0.43 s at 1080p card).

## Exactness

- GPU goldens (`q199.sh` -> `golden.log`): kernels mean / p99 identical to LOG 198 on all three refs, card path and
  all gates (flowseek-t 0.0071346 / 0.040329 and 0.0068084 / 0.037992; bound 0.0077 / 0.041). Portable unchanged.
- test_flow_flowseek on GPU: 8 passed (card path). With SEGON listing every gate, `test_fvm_conv...[extra0]` fails
  by construction: it checks that the tails are off when the card lists only fvm_conv, and SEGON adds cutlass_conv
  to every card. The other 7 pass.
- CPU light (test_flow_flowseek, policy, contract, docs): 2898 passed, 68 skipped.
