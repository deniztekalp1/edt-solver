import csv,os,json,subprocess,sys
from pathlib import Path
src=Path(os.environ.get('repo','.'))/'benchmarks/cache/instances'
dev=[line.strip().split('.mps')[0] for line in open('benchmarks/manifests/tier1_dev20.txt')]
d=Path('ab');d.mkdir(exist_ok=True)
for name in (sys.argv[1:] or dev):
 for pos,binary in enumerate(['baseline','session-bin','session-bin','baseline']):
  out=d/f'{name}.{pos}.json'
  if out.exists():continue
  p=subprocess.run(['./'+binary,'solve',src/(name+'.mps.gz'),'--threads','1','--deterministic','--seed','42','--node-limit','12','--lp-iteration-limit','45000','--quiet','--json-out',out])
  if p.returncode not in (0,2):raise RuntimeError((name,p.returncode))
 print(name,flush=True)
