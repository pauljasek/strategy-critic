"""Compare running-best EVAL mean and best_opt at matched iterations across runs.
usage: compare_at_iter.py ENV iters... -- tag1 tag2 ..."""
import re, sys
env=sys.argv[1]; a=sys.argv[2:]; k=a.index('--'); its=[int(x) for x in a[:k]]; tags=a[k+1:]
def parse(tag):
    cur=0; best=None; opt=None; ev={}; op={}
    txt=open(f'checkpoints/{tag}/{env}/train.log',errors='ignore').read().replace('\r','\n')
    for l in txt.split('\n'):
        m=re.search(r'\[iter (\d+)\].*best_opt=\s*([\d.+-]+)',l)
        if m: cur=int(m[1]); opt=float(m[2]); op[cur]=opt; ev[cur]=best
        m=re.search(r'EVAL theta.*?mean=([+-]?\d+\.\d+)',l)
        if m:
            v=float(m[1]); best=v if best is None or v>best else best; ev[cur]=best
    return ev,op,cur
print('run | cur | '+' | '.join(f'it{i}: bestEval/opt' for i in its))
for t in tags:
    try: ev,op,cur=parse(t)
    except Exception as e: print(t,'ERR',e); continue
    row=[]
    for i in its:
        if i>cur: row.append('-'); continue
        j=max(x for x in ev if x<=i); row.append(f'{ev[j]:.0f}/{op[max(x for x in op if x<=i)]:.0f}' if ev[j] is not None else f'n/a/{op[max(x for x in op if x<=i)]:.0f}')
    print(t,'|',cur,'|',' | '.join(row))
