import timm, torch, gc
from fastforks._optimize import optimize
m = timm.create_model("coatnet_rmlp_nano_rw_224", pretrained=False, num_classes=3).eval()
fm = optimize(m, mode="portable", device=torch.device("cpu"), fp16=False, family="cnn")
print("report", {k: v for k, v in fm.report.items() if "rel" in k})
print("net", type(fm.net).__name__, "same", fm.net is m)
print("net bufs", [(n, b.dtype) for n, b in fm.net.named_buffers() if "rel_bias" in n][:2])
print("orig bufs", [(n, b.dtype) for n, b in m.named_buffers() if "rel_bias" in n][:2])
print("consts", [(n, getattr(fm.net, n).dtype) for n in dir(fm.net) if "tensor_constant" in n][:3])
