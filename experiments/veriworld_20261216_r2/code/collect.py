"""Combine approved task-level statistics without copying individual observations."""
import json
from pathlib import Path
def read(path):
    return json.loads(Path(path).read_text())
main, sens = {}, {}
for k in ('outer','dev',4,7,8,9,24,27,28,29):
    r=read(f'summary_{k}.json')
    e=read(f'additional_{k}.json')
    assert abs(r['stats']['G0.5_V'][0]-e['G_V'][0])<1e-7
    main[k]=dict(r,extra=e)
    if isinstance(k,int):
        s=read(f'robust_{k}.json')
        assert abs(s['stats']['G_V512'][0]-r['stats']['G0.5_V'][0])<1.e-7
        sens[k]=s
for name,x in [('aggregate',main),('sensitivity',sens)]:
    Path(name+'.json').write_text(json.dumps(x,allow_nan=False))
