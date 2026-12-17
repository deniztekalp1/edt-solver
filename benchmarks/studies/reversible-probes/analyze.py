import csv,sys,statistics
from pathlib import Path
def get(f):
 rows=list(csv.reader(open(f)))
 return [[r for r in rows if r and r[0]=='P' and int(r[2])==m] for m in range(5)],sum(float(r[1]) for r in rows if r and r[0]=='C')
def stats(name,rows):
 for m,rr in enumerate(rows):
  if not rr:continue
  sm=lambda i:sum(float(r[i]) for r in rr)
  total=sm(3)
  print(name,m,len(rr),round(total*1000,2),*[round(sm(i)/total*100,2) for i in [4,5,6,7,8,10,11]],int(sm(9)),int(sm(12)),len(rr)-int(sm(14)),len(rr)-int(sm(15)),sum(r[18]=='0' for r in rr))
if __name__=='__main__':
 print('instance mode probes ms prep% load% primal% simplex% cert% fact% restore% refs iters bitDiff statusDiff noSnap')
 agg=[[] for _ in range(5)];cap=0
 for path in sys.argv[1:]:
  for f in sorted(Path(path).glob('*.csv')):
   if not f.with_suffix('.json').exists():continue
   rows,c=get(f);cap+=c
   if 'all' not in sys.argv:stats(f.stem,rows)
   for a,b in zip(agg,rows):a.extend(b)
 stats('total',agg);print('capture seconds',cap)
