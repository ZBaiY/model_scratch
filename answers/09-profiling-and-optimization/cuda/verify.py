"""UNRUN: future NVIDIA-machine numerical driver. Not imported by run_all.py."""
import ctypes as C
from pathlib import Path
import torch


class Runner:
    def __init__(self):
        self.lib = C.CDLL(str(Path(__file__).with_name('libreference.so')))
        self.lib.reference_run.argtypes = [C.c_char_p] + [C.c_void_p, C.c_size_t]*6 + [C.c_uint32]*5 + [C.c_float]*2
        self.lib.reference_run.restype = C.c_int
        self.lib.reference_last_error.restype = C.c_char_p

    def run(self, name, a, *, b=None, c=None, ix=None, rp=None, count, n, m=1, k=1, d=1, flag=0, lr=.01, eps=1e-5):
        arrays = [a, b, c, ix, rp]
        arrays = [(torch.zeros(1, dtype=torch.int32 if i>=3 else torch.float32) if value is None
                   else value.detach().cpu().contiguous().to(torch.int32 if i>=3 else torch.float32))
                  for i, value in enumerate(arrays)]
        out = torch.full((count,), torch.nan, dtype=torch.float32)
        args = []
        for arr in arrays+[out]:
            args += [arr.data_ptr(), arr.numel()]
        status = self.lib.reference_run(name.encode(), *args, n, m, k, d, flag, lr, eps)
        if status:
            raise RuntimeError(self.lib.reference_last_error().decode())
        return out


def close(a, b, label):
    torch.testing.assert_close(a.reshape(-1), b.reshape(-1).float(), atol=3e-4, rtol=3e-4)
    print('PASS', label)


def verify():
    torch.manual_seed(7)
    r = Runner()
    for size in [1, 257, 1031]:
        a, b, c = [torch.randn(size) for _ in range(3)]
        close(r.run('k01_copy', a, n=size, count=size), a, 'K01 copy')
        close(r.run('k01_add', a, b=b, n=size, count=size), a+b, 'K01 add')
        close(r.run('k04_fused', a, b=b, c=c, n=size, count=size), torch.relu(a*b+c), 'K04 fused')
        close(r.run('k08_sgd', a, b=b, n=size, count=size), a-.01*b, 'K08 SGD')
        for flag in [0, 1]:
            partial = a
            while True:
                partial = r.run('k03_reduce', partial, n=partial.numel(), flag=flag, count=(partial.numel()+255)//256)
                if partial.numel() == 1:
                    break
            close(partial, a.max().reshape(1) if flag else a.sum().reshape(1), 'K03 reduce')
    n,m,k = 19,23,17
    a,b = torch.randn(n,k),torch.randn(k,m)
    for name in ['k05_gemm','k05_gemm_tiled']:
        close(r.run(name,a,b=b,n=n,m=m,k=k,count=n*m), a@b, name)
    x = torch.randn(19,35)
    for name in ['k02_transpose','k02_transpose_tiled']:
        close(r.run(name,x,n=19,m=35,count=x.numel()),x.T.contiguous(),name)
    close(r.run('k03_rows',x,n=19,m=35,count=19),x.sum(-1),'K03 rows')
    close(r.run('k06_softmax',x,n=19,m=35,count=x.numel()),x.softmax(-1),'K06 softmax')
    masked = x.clone();masked[0] = -torch.inf
    expected = masked.softmax(-1);expected[0] = 0
    close(r.run('k06_softmax',masked,n=19,m=35,count=x.numel()),expected,'K06 all masked')
    g,beta = torch.randn(35),torch.randn(35)
    close(r.run('k07_layernorm',x,b=g,c=beta,n=19,m=35,count=x.numel()),
          torch.nn.functional.layer_norm(x,(35,),g,beta),'K07 norm')
    ids = torch.tensor([0,2,2,0,3,2,3],dtype=torch.int32)
    grad,hessian = torch.randn(7),torch.ones(7)
    expected = torch.zeros(5,3)
    for i, index in enumerate(ids.tolist()):
        expected[index] += torch.tensor([1,grad[i],hessian[i]])
    close(r.run('k09_histogram',grad,b=hessian,ix=ids,n=7,m=5,count=15),expected,'K09 histogram')
    ids = torch.tensor([1,1,0,2,1],dtype=torch.int32)
    features,messages = torch.randn(4,3),torch.randn(5,3)
    close(r.run('k10_gather',features,ix=ids,n=4,m=5,d=3,count=15),features[ids.long()],'K10 gather')
    expected = torch.zeros(4,3).index_add(0,ids.long(),messages)
    close(r.run('k10_scatter',messages,ix=ids,n=4,m=5,d=3,count=12),expected,'K10 scatter')
    rp,cols = torch.tensor([0,1,4,5,5],dtype=torch.int32),torch.tensor([1,0,0,2,1],dtype=torch.int32)
    for flag in [0,1]:
        expected = torch.zeros(4,3)
        for row in range(4):
            selected = features[cols[rp[row]:rp[row+1]].long()]
            if len(selected):
                expected[row] = selected.mean(0) if flag else selected.sum(0)
        close(r.run('k11_csr',features,ix=cols,rp=rp,n=4,d=3,flag=flag,count=12),expected,'K11 CSR')
    scores = torch.randn(5)
    expected = torch.cat([scores[rp[row]:rp[row+1]].softmax(0) for row in range(4)])
    close(r.run('k12_segment_softmax',scores,rp=rp,n=4,count=5),expected,'K12 segmented')
    gates,old = torch.randn(3,28),torch.randn(3,7)
    ii,ff,gg,oo = gates.chunk(4,-1)
    cn = ff.sigmoid()*old+ii.sigmoid()*gg.tanh()
    expected = torch.cat((oo.sigmoid()*cn.tanh(),cn),-1)
    close(r.run('k13_lstm',gates,b=old,n=3,d=7,count=42),expected,'K13 LSTM')
    for n,d in [(17,7),(3,64)]:
        q,k,v = [torch.randn(n,d)*.2 for _ in range(3)]
        for flag in [0,1]:
            score = q@k.T/d**.5
            if flag:
                score = score.masked_fill(~torch.ones(n,n,dtype=torch.bool).tril(),-torch.inf)
            close(r.run('k14_attention',q,b=k,c=v,n=n,d=d,flag=flag,count=n*d),score.softmax(-1)@v,'K14 attention')


if __name__ == '__main__':
    verify()
