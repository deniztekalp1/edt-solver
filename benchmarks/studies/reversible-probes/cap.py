from pathlib import Path
import subprocess,sys,os,resource,json,time
r=Path(os.environ.get('repo','.'))/'benchmarks/cache/instances'
p=Path('cap-ab');p.mkdir(exist_ok=True)
names=sys.argv[1:] or ['rd-rplusc-21','neos-4722843-widden','neos-4300652-rahue']
for i,name in enumerate(names):
 for j in [0,1,2,3]:
  engine=['baseline','cap-bin'][(j in [1,2])^(i%2)]
  out=p/f'{name}.{j}.json'
  if out.exists():continue
  args=['./'+engine,'solve',str(r/(name+'.mps.gz')),'--threads','1','--seed','42','--deterministic','--node-limit','3','--lp-iteration-limit','30000','--quiet','--json-out',str(out)]
  pid=os.posix_spawn(args[0],args,os.environ)
  _,code,usage=os.wait4(pid,0)
  assert os.waitstatus_to_exitcode(code) in (0,2),(name,code)
  d=json.load(open(out));t=d['telemetry']
  info={'name':name,'engine':engine,'order':j,'cpu_s':usage.ru_utime+usage.ru_stime,'rss_bytes':usage.ru_maxrss,'wall_s':d['wall_time_s'],'sb_s':t['search']['strong_branch_time_s'],'refs':t['lp']['refactorizations'],'sb_iters':t['search']['strong_branch_lp_iters'],**{k:d[k] for k in ['status','lp_iters','primal_bound','dual_bound','nodes']}}
  print(json.dumps(info),flush=True)
