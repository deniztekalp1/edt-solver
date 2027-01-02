import pathlib,sys,subprocess,os,json
from pathlib import Path
r=Path(os.environ.get('repo','.'))/'benchmarks/cache/instances'
dev=[x.strip().split('.mps')[0] for x in open('benchmarks/manifests/tier1_dev20.txt')]
panel='sp97ar rail507 glass-sc blp-ar98 leo1 neos-1582420 csched007 proteindesign121hz512p9 pg piperout-27 neos-1456979 neos-1445765'.split()
for rep in range(int(os.getenv('REPS','1'))):
 for name in (sys.argv[1:] or dev+panel):
  path=Path(os.getenv('OUT','runs'))/str(rep)
  path.mkdir(parents=True,exist_ok=True)
  with open(path/(name+'.csv'),'w') as log:
   proc=subprocess.run([os.getenv('BIN','./replay'),'solve',r/(name+'.mps.gz'),'--seed','42','--deterministic','--threads','1','--node-limit',os.getenv('NODES','12'),'--lp-iteration-limit',os.getenv('ITERS','45000'),'--quiet','--json-out',path/(name+'.json')],stderr=log)
  if proc.returncode not in [0,2]:print('ERROR',name,proc.returncode,flush=True);continue
  data=json.load(open(path/(name+'.json')))
  print(rep,name,data['status'],data['nodes'],data['lp_iters'],sum(l.startswith('P,') and l.split(',')[2]=='0' for l in open(log.name)),flush=True)
