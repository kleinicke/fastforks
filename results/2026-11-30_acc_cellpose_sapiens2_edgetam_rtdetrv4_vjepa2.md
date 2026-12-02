# Accuracy rows: cellpose-sam, sapiens2-pose, sapiens2-seg, edgetam, rtdetrv4, vjepa2 (2026-11-30)
Commits c0606f892 / d5364b118 (branch dev/v0.3.1-clean), GPU RTX 5060 Ti, torch 2.14.1+cu130, via gpulock-low in capped systemd units (raw: results/raw/acc_r5/).
Commands (all `.venv/bin/python tools/...`): `eval_cellpose.py --tiers upstream,upstream16,portable32,portable --every 1`; `eval_coco.py run --task pose|promptable_segmentation|detection --every 10 --budget 170 --models ... --tiers portable32,portable,kernels` + `summarize --rows`; `eval_segmentation.py --models sapiens2-seg-0.4b,sapiens2-seg-1b --every 10`; `eval_features.py --models vjepa2-vitl-fpc64-256,vjepa2-vitg-fpc64-256 --tiers upstream,portable32,portable,kernels`.
Rows: results/2026-11-30_acc_{cellpose_sam,sapiens2_pose,sapiens2_seg,edgetam,rtdetrv4,vjepa2}.jsonl -> docs/data/{detection,pose,segmentation,promptable_segmentation,features}_eval.jsonl.
- cellpose-sam, DSB2018 (134 images; the local copy holds 134 of the 670 stage1_train images): AP50/75/90/DSB mean original fp32 85.02/66.75/28.98/60.85, original bf16 84.95/66.84/29.16/60.89, portable fp16 85.80/66.82/29.39/61.30 (portable32 61.20).
- sapiens2-pose (COCO keypoint AP, GT boxes, every 10th, Goliath-308 mapped to the 17 COCO joints, wrists = Goliath 62/41): 0.4b 80.30, 1b 80.97 (fp32 identical). No kernels backend, no original adapter.
- sapiens2-seg (COCO persons every 10th, mIoU / person IoU): 0.4b 76.52 / 60.75, 1b 79.47 / 64.87. No kernels backend.
- edgetam (COCO point prompts, best-of-3 mIoU): portable 50.37, kernels 50.28, portable32 50.38.
- rtdetrv4 box mAP (COCO every 10th), portable / kernels: s 51.36 / 51.45, m 53.56 / 53.58, l 55.25 / 55.29, x 57.83 / 57.86.
- vjepa2 kNN top-1 (ImageNet, 10000 labelled / 5000 test): vitl original 33.28, portable 33.34; vitg original 45.38, portable 45.40. No kernels backend.
