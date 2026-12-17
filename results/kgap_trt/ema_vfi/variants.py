import pathlib, shutil, subprocess
root = pathlib.Path.home() / ".cache/ff_r5_tmp/ema/var"
M = "src/fastforks/interpolation/models/ema_vfi/model.py"
W = "src/fastforks/kernels/ema_warp/__init__.py"
# change name -> (file, new text, old text)
ch = {
 "stack": (W, '''        # The cat in channels-last order: `cat` alone picks NCHW for a one-channel piece (a transposing copy here).
        pieces = [x.to(out.dtype) for x in inputs]
        cat = torch.empty((batch, prefix, h, w), dtype=out.dtype, device=out.device, memory_format=torch.channels_last)
        out[:, :prefix].copy_(torch.cat(pieces, 1, out=cat))
''', '''        out[:, :prefix].copy_(torch.cat([x.to(out.dtype) for x in inputs], 1))
'''),
 "backbone": (M, "x = x if channels_last and _eager_cuda(x) else x.contiguous()", "x = x.contiguous()"),
 "shuffle": (M, "motion = _shuffle4(motion) if cl and _eager_cuda(motion) else hd.upsample(motion)", "motion = hd.upsample(motion)"),
 "headcat": (M, "y = hd.conv(_cat_cl(pieces) if cl else torch.cat(pieces, 1)).float()", "y = hd.conv(torch.cat(pieces, 1)).float()"),
 "featcat": (M, "feat = _cat_cl(pieces) if cl else torch.cat(pieces, 1)", "feat = torch.cat(pieces, 1)"),
 "zeros": (M, '''        zeros = torch.zeros(
            (flow.shape[0], pad, *flow.shape[2:]), dtype=features[0].dtype, device=flow.device
        ).contiguous(memory_format=torch.channels_last)
''', '''        zeros = features[0].new_zeros((1, 1, 1, 1)).expand(flow.shape[0], pad, *flow.shape[2:])
'''),
}
shutil.rmtree(root, ignore_errors=True)
for keep in ch:
    d = root / keep
    (d / "src").mkdir(parents=True)
    subprocess.run(f"git archive HEAD src/fastforks | tar -x -C {d}", shell=True, check=True)
    for f in (M, W):
        shutil.copy(f, d / f)
    for name, (f, new, old) in ch.items():
        if name == keep:
            continue
        p = d / f
        s = p.read_text()
        assert s.count(new) == 1, (name, keep)
        p.write_text(s.replace(new, old))
print("ok")
