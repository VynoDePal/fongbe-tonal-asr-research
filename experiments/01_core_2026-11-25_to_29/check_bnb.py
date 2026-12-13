import torch
import bitsandbytes as bnb
print("bnb",bnb.__version__,"gpu",torch.cuda.get_device_capability(0))
m=torch.nn.Linear(1280,1280).cuda()
opt=bnb.optim.AdamW8bit(m.parameters(),lr=1e-3)
x=torch.randn(64,1280,device="cuda")
for i in range(5):
    loss=(m(x)**2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    print("pas",i,"perte %.5f"%loss.item())
st=opt.state[m.weight]; print("etats",{k:(v.dtype,tuple(v.shape)) for k,v in st.items() if torch.is_tensor(v)})
print("BNB_OK")
