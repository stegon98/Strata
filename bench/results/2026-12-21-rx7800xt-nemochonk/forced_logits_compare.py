import numpy as np, os, sys
S=os.environ['S']+'/runs/tf_'
V=262144
ids=[int(x) for x in open(S+'origA.bin.ids')]
def load(n):
    a=np.memmap(S+n+'.bin',np.float32,'r').reshape(-1,V); return a
def lp(x):
    x=x.astype(np.float64); m=x.max(); y=x-m; return y-np.log(np.exp(y).sum())
R=load('origA')
for n in sys.argv[1:]:
    T=load(n); kl=[];top=0;nll=[];nr=[];mx=0
    for i in range(len(R)):
        p=lp(R[i]);q=lp(T[i]); kl.append(float((np.exp(p)*(p-q)).sum())); top+=p.argmax()==q.argmax()
        if i<len(ids): nll.append(-q[ids[i]]); nr.append(-p[ids[i]])
    kl=np.array(kl); print(f"{n:10s} vs origA: top1 {top}/{len(R)}  KL mean {kl.mean():.5f} median {np.median(kl):.5f} max {kl.max():.4f}  first(prefill) {kl[0]:.5f} | NLL {np.mean(nll):.4f} (origA {np.mean(nr):.4f})")
