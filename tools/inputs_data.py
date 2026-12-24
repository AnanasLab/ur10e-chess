from pathlib import Path
import sys,json,cv2,numpy as np,time
sys.path.insert(0,'variable/v2')
import training_inputs as prep
import gallery_labels as lab
src=Path('../../work/inputs')
lab.src=src
lab.out=src/'labels'
lab.out.mkdir(exist_ok=True)
out=Path('../chess-design/inputs')
out.mkdir(exist_ok=True)
jobs=list(map(json.loads,(src/'jobs').read_text().splitlines()))
def box(mask):
    x,y,w,h=cv2.boundingRect(mask)
    return [x,y,x+w,y+h] if w else None
def crop(a,b):
    x,y,X,Y=b
    return a[y:Y,x:X]
def make(j):
    key=Path(j['output']).stem
    lab.annotate(j)
    d=lab.out/key
    raw=json.loads((d/'labels.json').read_text())
    objects=raw['objects']
    rgb=cv2.cvtColor(cv2.imread(str(d/'rgb.png')),cv2.COLOR_BGR2RGB)
    ids=cv2.imread(str(d/'ids.png'),0)
    rng=np.random.default_rng(j['scene']*109)
    corners=np.array(objects[0]['corners'])
    view=j['view']
    def region(rows,size,margin):
        boxes=np.array([o['visible_box'] for o in rows if o['visible_box']]).reshape(-1,2)
        # Approximate proposals include small localization errors, shared by clock pairs.
        return prep.square_crop(boxes+rng.uniform(-2,2,boxes.shape),size,margin)
    def save(task,M,size,target):
        dest=out/f"{j['scene']:02}-{task}"
        dest.mkdir(exist_ok=True)
        image=prep.input_rgb(rgb,M,size)
        visible=prep.map_mask(ids,M,size)
        rows=[]
        for o in objects:
            i=o['id']
            row={k:v for k,v in o.items() if k not in ['full_box','visible_box','visible_fraction','full_pixels','visible_pixels','projected_bounds','outside_1px','truncated']}
            row['visible_box']=box((visible==i).astype('uint8'))
            row['visible_pixels']=int((visible==i).sum())
            row['source_clipped']=o.get('truncated',False)
            if o.get('full_box'):
                mask=np.zeros_like(ids)
                crop(mask,o['full_box'])[:]=cv2.imread(str(d/f'full-{i}.png'),0)
                full=prep.map_mask(mask,M,size)
                b=box(full)
                if not b and i!=1:continue
                row['full_box']=b
                if b:
                    assert not ((visible==i)&(full==0)).any()
                    row['visible_fraction']=round(row['visible_pixels']/int(np.count_nonzero(full)),5)
                    row['crop_clipped']=min(b[:2])==0 or max(b[2:])==size
                    lab.write(dest/f'full-{i}.png',crop(full,b))
            elif not row['visible_box']:continue
            for name in ['corners','grid','base','grasp','contacts','axis']:
                if name in o:row[name]=prep.map_points(M,o[name]).round(3).tolist()
            rows.append(row)
        assert any(o['id']==target and o['visible_box'] for o in rows),(key,task,target)
        edge=np.zeros_like(visible)
        cv2.polylines(edge,[np.rint(rows[0]['corners']).astype(np.int32)],True,255,2)
        edge[visible!=1]=0
        lab.write(dest/'input.png',image[:,:,::-1])
        lab.write(dest/'ids.png',visible)
        lab.write(dest/'edge.png',edge)
        meta={k:raw[k] for k in ['scene','view','K','T_world_cam','T_world_board','T_world_clock','fen','tilt','size']}
        meta.update(task=task,target=target,input_size=size,source_to_input=M.tolist(),input_to_source=np.linalg.inv(M).tolist(),objects=rows)
        (dest/'target.json').write_text(json.dumps(meta,ensure_ascii=False,allow_nan=False))
        x,t=prep.load_example(dest)
        assert x.shape==(3,size,size) and x.dtype==np.float32
        restored=np.rint((x.transpose(1,2,0)*prep.STD+prep.MEAN)*255).astype('uint8')
        assert np.array_equal(restored,image)
        assert np.array_equal(t['visible_ids'],visible)
        assert np.max(abs(prep.map_points(np.linalg.inv(M),rows[0]['corners'])-corners))<.02
    big=prep.DETECT_SIZE
    small=prep.DETAIL_SIZE
    if view=='search':
        w,h=j['size']
        save('search',prep.square_crop([[-.5,-.5],[w-.5,h-.5]],big,0),big,1)
    if view in ('search','alternate'):
        save('clock' if view=='search' else 'other',region(objects[2:4],small,.10),small,4)
    if view=='aligned':
        approx=corners+rng.uniform(-1.5,1.5,corners.shape)
        save('pieces',prep.board_crop(approx),big,1)
        pieces=[o for o in objects if o.get('square')]
        chosen=sorted(pieces,key=lambda o:o['symbol'])[j['scene']*7%len(pieces)]
        save('detail',region([chosen],small,.30),small,chosen['id'])
        assert all(o['visible_box'] for o in pieces)
        assert not ((ids==5)&(cv2.fillConvexPoly(np.zeros_like(ids),np.rint(corners).astype('int32'),1)>0)).any()
    if view=='side':
        # Include the projected head volume along the far edge using the known board height range.
        projection=np.linalg.inv(j['T_world_cam'])@j['T_world_board']
        top=np.array([[x,y,.098,1] for x in [-.19,.19] for y in [-.19,.19]])
        uv=top@projection[:3].T@np.array(j['K']).T
        region_points=np.vstack([corners,uv[:,:2]/uv[:,2:]])
        candidates=[o for o in objects if o.get('square') and o['visible_pixels']>30]
        chosen=min(candidates,key=lambda o:abs(o['visible_fraction']-.5))
        save('side',prep.square_crop(region_points,big,.04),big,chosen['id'])
    if view=='close':
        chosen=next(o for o in objects if o.get('square')==j['target'])
        save('knight',region([chosen],small,.28),small,chosen['id'])
    if view=='reserve':
        stock=[o for o in objects if o.get('support')=='table' and o['visible_box']]
        chosen=stock[0]
        centre=np.mean(np.array(chosen['visible_box']).reshape(2,2),axis=0)
        nearby=[o for o in stock+[objects[5]] if o['visible_box'] and np.linalg.norm(np.mean(np.array(o['visible_box']).reshape(2,2),axis=0)-centre)<180]
        save('reserve',region(nearby,big,.22) if len(nearby)>1 else prep.square_crop([centre-80,centre+80],big,0),big,chosen['id'])
    (src/(key+'.done')).touch()
if __name__=='__main__':
    while True:
        pending=0
        for j in jobs:
            p=Path(j['output'])
            done=p.with_suffix('.done')
            if done.exists() and '--force' not in sys.argv and done.stat().st_mtime>=max(p.stat().st_mtime,p.with_suffix('.npy').stat().st_mtime, (src/'jobs').stat().st_mtime):continue
            if p.with_suffix('.npy').exists():make(j)
            else:pending+=1
        if not pending or '--once' in sys.argv or '--force' in sys.argv:break
        time.sleep(4)

