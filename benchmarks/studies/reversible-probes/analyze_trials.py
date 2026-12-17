import json,csv,statistics as st
from pathlib import Path
def report(name,rows):
 print(name,len(rows))
 with open(name+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for panel in ['matrix-runs','large-runs']:
 rows=[]
 for file in sorted(Path(panel+'/0').glob('*.csv')):
  data=list(csv.reader(open(file)))
  for m in range(4 if panel=='matrix-runs' else 2):
   p=[r for r in data if r and r[0]=='P' and int(r[2])==m]
   capture=sum(float(r[1]) for r in data if r and (r[0]=='C' or (r[0]=='B' and m==1)))
   sm=lambda i:sum(float(r[i]) for r in p)
   rows.append(dict(name=file.stem,mode=m,n=len(p),capture_s=capture,probe_s=sm(3),combined_s=capture+sm(3),refactors=int(sm(9)),iters=int(sm(12)),diff=len(p)-int(sm(14)),status_diff=len(p)-int(sm(15))))
 report(panel,rows)
 for m in range(2):
  print(m,sum(r['combined_s'] for r in rows if r['mode']==m))
for panel in ['ab','cap-ab']:
 rows=[]
 for name in sorted(f.name[:-7] for f in Path(panel).glob('*.0.json')):
  if panel=='ab':
   data=[json.load(open(f'ab/{name}.{i}.json')) for i in range(4)]
   for i,d in enumerate(data):
    d.update(engine='baseline' if i in (0,3) else 'session-bin',wall_s=d['wall_time_s'],sb_s=d['telemetry']['search']['strong_branch_time_s'])
   keys=['wall_s','sb_s']
  else:
   data=[json.loads(l) for l in open('cap.jsonl') if json.loads(l)['name']==name]
   keys=['wall_s','sb_s','cpu_s','rss_bytes','refs']
  if len(data)!=4:continue
  a,b=[[d for d in data if (d['engine']=='baseline')==flag] for flag in (True,False)]
  diff=lambda v:','.join(k for k in ['status','nodes','lp_iters','primal_bound','dual_bound','cuts_applied'] if len(set(d.get(k) for d in v))>1)
  row=dict(name=name,diff=diff(data),repeat=diff(a) or diff(b))
  for k in keys:
   row['A_'+k],row['B_'+k]=[st.mean(d[k] for d in v) for v in (a,b)]
  rows.append(row)
  if row['diff'] or panel!='ab':print(row)
 if rows:
  report(panel,rows)
  for k in keys:
   pairs=[(r['A_'+k],r['B_'+k]) for r in rows if r['A_'+k]]
   print(k,sum(a for a,b in pairs),sum(b for a,b in pairs),st.median(b/a for a,b in pairs),sum(b<a for a,b in pairs),len(pairs))
