"""usage: bench.py NAME [--exe E] [--gen N] [--set k=v ...] [--extra 'args'] [--prompts chat|long] ; env passes through"""
import os,json,subprocess as sp,pathlib,sys,time,shutil,argparse,re
S=pathlib.Path(__file__).resolve().parent; R=S.parents[2]; (S/'runs').mkdir(exist_ok=True)
sys.path.insert(0,str(R/'terminal/tools'))
import nemochonk_tokenizer as nt
ap=argparse.ArgumentParser(); ap.add_argument('name'); ap.add_argument('--exe',required=True)
ap.add_argument('--gen',type=int,default=96); ap.add_argument('--set',action='append',default=[]); ap.add_argument('--extra',default='')
ap.add_argument('--prompts',default='chat'); ap.add_argument('--wrap',default=''); ap.add_argument('--rounds',type=int,default=1)
ap.add_argument('--eprof',default=str(S/'orig/cal.eprof'))
o=ap.parse_args()
cfg=json.load(open(R/'strata-nemochonk-q4.json')); tok=nt.load_dir(cfg['tokenizer']); a=cfg['args'][:]
def flag(k,v):
    if '--'+k in a: a[a.index('--'+k)+1]=str(v)
    else: a.extend(['--'+k,str(v)])
flag('vram-reserve-gb',2.8); ep=S/'runs'/(o.name+'.eprof'); shutil.copyfile(o.eprof,ep); flag('expert-profile',ep)
for kv in o.set: k,v=kv.split('=',1); flag(k,v)
a+=o.extra.split()
chat=['Spiega a un principiante come funziona il ciclo dell’acqua. Descrivi ogni fase con un esempio concreto e concludi con tre domande di verifica.',
'Scrivi una funzione Python che riceve una lista di parole e le raggruppa per lunghezza. Includi docstring, annotazioni di tipo e tre test con assert. Spiega la complessità.',
'Racconta in italiano in almeno 250 parole la storia di una giovane restauratrice di orologi che trova una lettera misteriosa nel suo laboratorio a Trieste. Comincia con una battuta di dialogo.',
'Write a detailed technical guide on how to improve performance in a video editing application. Use a numbered list of ten items and concrete examples.']
doc=(R/'docs/AMD_HIP.md').read_text()
long=['Riassumi in italiano questo documento in dieci punti.\n\n'+doc[:7000],'Which build flags are described in this text? List them.\n\n'+doc[7000:16000]]
P={'chat':chat,'long':long,'all':chat+long,'one':chat[:1]}[o.prompts]
gpu=next(pathlib.Path('/sys/class/drm').glob('card[0-9]/device/mem_info_vram_used'))
if int(gpu.read_text())>4*1024**3: sys.exit('GPU occupata')
log=open(S/'runs'/(o.name+'.log'),'w'); out=open(S/'runs'/(o.name+'.jsonl'),'w')
cmd=o.wrap.split()+[o.exe,'--serve',*a]; print(cmd,file=log,flush=True)
p=sp.Popen(cmd,stdout=sp.PIPE,stdin=sp.PIPE,text=True,stderr=log,cwd=R)
minfree=1e9
try:
    for line in p.stdout:
        if line.startswith('READY'): break
    else: raise RuntimeError('load')
    tot=[0,0,0,0,0,0]
    for rd in range(o.rounds):
      for i,pr in enumerate(P):
        ids=tok.encode('<s>[INST]'+pr+'[/INST]',parse_special=True)
        p.stdin.write(f'GEN {o.gen} temperature=0 seed=42 '+','.join(map(str,ids))+'\n'); p.stdin.flush()
        rep=[]
        for line in p.stdout:
            if line.startswith('T '): rep.append(int(line.split()[1]))
            if line.startswith('ERR'): raise RuntimeError(line)
            if line.startswith('DONE'):
                d=line.split()[1:]; free=(17163091968-int(gpu.read_text()))//1048576; minfree=min(minfree,free)
                g,n=int(d[0]),int(d[1]); pf,dc=float(d[2]),float(d[3])
                print(f'  {i} new={n:5d} gen={g} prefill={n/pf*1000:7.1f} decode={(g-1)/dc*1000:6.2f} mtp={d[5]}/{d[6]} hit={int(d[8])/max(1,int(d[9])):.3f} free={free}',flush=True)
                tot[0]+=n;tot[1]+=pf;tot[2]+=g-1;tot[3]+=dc;tot[4]+=int(d[8]);tot[5]+=int(d[9])
                print(json.dumps(dict(i=i,done=d,tokens=rep,text=tok.decode(rep))),file=out,flush=True); break
        else: raise RuntimeError('no DONE')
    print(f'{o.name}: prefill {tot[0]/tot[1]*1000:.2f}  decode {tot[2]/tot[3]*1000:.2f} tok/s  hit {tot[4]/tot[5]:.3f}  minfree {minfree} MiB',flush=True)
finally:
    if p.poll() is None:
        try: p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait(60)
        except Exception: p.terminate()
