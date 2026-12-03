import torch,time,statistics as S,numpy as np
from fastforks._core.image import to_rgb_batch
d=torch.device("cuda")
def t(f,n=40):
    for _ in range(5): f()
    torch.cuda.synchronize(); r=[]
    for _ in range(n):
        a=time.perf_counter(); f(); torch.cuda.synchronize(); r.append((time.perf_counter()-a)*1e3)
    return S.median(r)
f32=torch.rand(1,3,1080,1920); u8=(f32*255).to(torch.uint8); np8=u8[0].permute(1,2,0).contiguous().numpy()
pin=torch.empty_like(f32).pin_memory()
print("api fp32 chw",t(lambda:to_rgb_batch(f32,d)))
print("api u8 chw",t(lambda:to_rgb_batch(u8,d)))
print("api np u8 hwc",t(lambda:to_rgb_batch(np8,d)))
print("raw pageable fp32",t(lambda:f32.to(d,non_blocking=True)))
def staged(): pin.copy_(f32); return pin.to(d,non_blocking=True)
print("staged pinned fp32",t(staged))
print("preexisting pinned",t(lambda:pin.to(d,non_blocking=True)))
print("range check only",t(lambda:(lambda x:(x.aminmax()))(f32.to(d))))
