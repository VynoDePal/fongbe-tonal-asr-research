import os,time,torch,torch.distributed as dist
dist.init_process_group('nccl'); r=dist.get_rank(); torch.cuda.set_device(r)
x=torch.ones(317_390_592,device='cuda',dtype=torch.float32)
for _ in range(2): dist.all_reduce(x)
torch.cuda.synchronize(); t=time.time()
for _ in range(5): dist.all_reduce(x)
torch.cuda.synchronize(); dt=(time.time()-t)/5
if r==0: print('ALLREDUCE_FP32_317M %.3fs bus_GBps %.2f'%(dt, 2*x.numel()*4/dt/1e9), 'ok', float(x[0]))
y=x.to(torch.bfloat16); torch.cuda.synchronize(); t=time.time()
for _ in range(5): dist.all_reduce(y)
torch.cuda.synchronize(); dt=(time.time()-t)/5
if r==0: print('ALLREDUCE_BF16_317M %.3fs'%dt)
dist.destroy_process_group()
