import importlib, pkgutil, os, sys
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "dispo", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), "archs", torch.cuda.get_arch_list())
    x = torch.randn(256, 256, device="cuda"); print("matmul ok", float((x @ x).sum()) == float((x @ x).sum()))
import fairseq2; print("fairseq2", fairseq2.__version__)
import omnilingual_asr as oa
root = os.path.dirname(oa.__file__); print("racine", root)
for dp, dn, fn in os.walk(root):
    dn[:] = [d for d in dn if d != "__pycache__"]
    for f in fn:
        if f.endswith((".py", ".yaml")): print(os.path.relpath(os.path.join(dp, f), root))
