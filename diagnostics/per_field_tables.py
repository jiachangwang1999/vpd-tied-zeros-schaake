"""GPT 2026-12-19. Per-field manuscript tables; retain pooled counts for verification."""
from pathlib import Path
import csv,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import config
p=Path(config.WORK_DIR)
def read(name):
 with (p/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
data=json.loads((p/'over_zeroed_contingency.json').read_text())['per_day']
arms=['rnd','trc','vpd'];codes=['RND','NBR','VPD'];names=['Random','Neighboring rainfall','VPD']
assert sorted(r['t'] for r in data)==list(range(731))
for r in data:
 for k in ['nwet0','nov0']:assert len({r[m][k] for m in arms})==1
n=len(data)*50
s={r['method']:r for r in read('summary.csv')}
v={r['method']:float(r['mean_vs']) for r in read('local_vs/summary.csv') if r['period']=='All' and r['score']=='amount'}
def total(k):return [sum(r[m][k] for r in data) for m in arms]
wet,dry=total('nwet0')[0],total('nov0')[0]
alliso=total('niso0');di=total('niso0_ov');wi=[a-b for a,b in zip(alliso,di)]
assert alliso==[int(s[m]['iso']) for m in codes]
dest=p/'per_field';dest.mkdir(exist_ok=True)
with (dest/'table1.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow(['Template','Wet forecasts per field','Wet share (%)','Isolated per field','Isolated share (%)','Isolation rate (%)'])
 for label,num,iso in [('Dry',dry,di[0]),('Wet',wet-dry,wi[0]),('All',wet,alliso[0])]:
  row=[label,num/n,100*num/wet,iso/n,100*iso/alliso[0],100*iso/num];w.writerow(row);print(row)
with (dest/'table2.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow(['Metric',*names,'Neighboring rainfall change (%)','VPD change (%)'])
 for label,x in [('Isolated wet cells per field - dry templates',di),('Isolated wet cells per field - wet templates',wi),('Isolated wet cells per field - total',alliso),('Variogram score (mm)',[v[m] for m in codes]),('Block fair CRPS (mm)',[float(s[m]['block']) for m in codes])]:
  row=[label,*([a/n for a in x] if label.startswith('Isolated') else x),*[100*(a/x[0]-1) for a in x[1:]]];w.writerow(row);print(row)
for j in (1,2):print(names[j],(di[0]-di[j])/n,100*(di[0]-di[j])/(alliso[0]-alliso[j]),100*di[j]/dry,100*wi[j]/(wet-dry))
