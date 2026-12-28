# GPT 2026-12-18: import only verified 1-degree blocks and >0 wet counts.
from pathlib import Path
import sys, json,csv,numpy as np
pkg=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(pkg))
import config,table1_contingency as tb
work=Path(config.WORK_DIR)
D=Path(config.PROD_DIR)/'paper_blocks'
rows=list(csv.DictReader((work/'daily.csv').open()))
per=[];scores={k:[] for k in ['obs20','rnd20','trc20','vpd20']}
for t in range(731):
 rec={'t':t}
 with np.load(D/f'{t:03}.npz') as z:
  for key in scores:scores[key].append(z[key])
  for j,(label,name) in enumerate(zip(['RND','NBR','VPD'],['rnd','trc','vpd'])):
   row=rows[3*t+j]
   wet,iso,dry,dryiso=map(int,z[label])
   assert row['method']==label and int(row['iso'])==iso and int(row['wet'])==wet
   assert abs(float(row['block'])-z[name+'20'].mean())<1e-10
   rec[name]=dict(nwet0=wet,niso0=iso,nov0=dry,niso0_ov=dryiso)
 per.append(rec)
stats={name:tb.table2x2(per,name,'0') for name in ['rnd','trc','vpd']}
np.savez_compressed(work/'block_scores.npz',**scores)
(work/'over_zeroed_contingency.json').write_text(json.dumps(dict(per_day=per,table2x2={'0':stats},scope='rain > 0 mm only')),'utf8')
print(stats['rnd'])
