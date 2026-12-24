from trial import *
import early_route,batch_link
links=(batch_link.Link(),Link())
i=54
for repeat in range(3):
    tag=f'latchFast{i:02}'
    d=load(W/(tag+'.json'))
    record={}
    t=time.perf_counter()
    _,plans=early_route.plan(links,pr.position(d),moves[i],d,record)
    elapsed=time.perf_counter()-t
    same=plans==json.loads((W/(tag+'.plan')).read_text())
    print(dump(dict(seconds=elapsed,same=same,**record)),flush=True)
