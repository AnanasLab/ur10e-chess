from pathlib import Path
import json,base64,cv2,numpy as np,sys
root=Path('outputs/chess-design')
data=root/'inputs'
src=Path('work/inputs')
tasks='search pieces side detail knight clock other reserve'.split()
def png(path):return 'data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()
def encode(im,ext='.png'):
    return 'data:image/'+('jpeg' if ext=='.jpg' else 'png')+';base64,'+base64.b64encode(cv2.imencode(ext,im)[1]).decode()
def tint(m,color,alpha):
    a=np.zeros((*m.shape,4),np.uint8)
    a[m]=[*color,alpha]
    return encode(a)
def poly(im,p,color,width=2):
    cv2.polylines(im,[np.rint(p).astype('int32')],True,color,width,cv2.LINE_AA)
def project(M,p):return cv2.perspectiveTransform(np.asarray(p,float).reshape(-1,1,2),M)[:,0]
def embed(key,value):
    return '<script type="application/json" id="'+key+'">'+json.dumps(value,ensure_ascii=False,separators=(',',':'))+'</script>'
def get(path):return json.loads(path.read_text())
def source(scene,view):
    path=src/f'{scene:02}-{view}.png'
    im=cv2.imread(str(path))
    labels=get(src/'labels'/path.stem/'labels.json')
    return im,labels['objects'][0]
def pitch(b):
    grid=np.array(b['grid']).reshape(9,9,2)
    return float(np.mean([np.linalg.norm(np.diff(grid,axis=k),axis=2).mean() for k in [0,1]]))
colors=[(200,215,41),(112,178,254),(255,145,92),(212,112,241),(150,230,65),(104,118,249)]
catalog=[];blocks=[];stats=[]
for i in range(1,16):
    if not (data/f'{i:02}-reserve/target.json').exists():continue
    row=dict(thumbs={},states=[])
    pitches=[]
    for view,field in [('search','before'),('aligned','after')]:
        im,b=source(i,view)
        pitches.append(pitch(b))
        poly(im,b['corners'],(217,255,65))
        row[field]=encode(cv2.resize(im,(896,504),interpolation=cv2.INTER_AREA),'.jpg')
    gain=pitches[1]/pitches[0]
    row['gain']=f'Сторона клетки {pitches[0]:.1f} → {pitches[1]:.1f} px, ×{gain:.2f}.'
    stats.append(pitches)
    for task in tasks:
        key=f'{i:02}-{task}'
        d=data/key
        meta=get(d/'target.json')
        n=meta['input_size']
        im,b=source(i,meta['view'])
        poly(im,b['corners'],(217,255,65),3)
        hull=project(np.array(meta['input_to_source']),[[0,0],[n-1,0],[n-1,n-1],[0,n-1]])
        poly(im,hull,(40,190,255),3)
        preview=encode(cv2.resize(im,(800,450),interpolation=cv2.INTER_AREA),'.jpg')
        target=next(o for o in meta['objects'] if o['id']==meta['target'])
        ids=cv2.imread(str(d/'ids.png'),0)
        edge=cv2.imread(str(d/'edge.png'),0)>0
        if task in ['clock','other']:
            row['states'].append(target['state'])
            t=np.linalg.inv(meta['T_world_board'])@meta['T_world_clock']
            gap=abs(t[0,3])-.21625-.07*abs(t[0,0])-.0465*abs(t[0,1])
            angle=np.rad2deg(np.arccos(abs(t[0,1])))
            fact=f"У линии {'a' if t[0,3]<0 else 'h'}. Зазор {100*gap:.1f} см, сдвиг {100*t[1,3]:+.1f} см, угол {angle:.1f}°."
        elif task=='pieces':fact=row['gain']+' Вырезка по четырём углам.'
        elif task=='search':fact='Поиск по всему кадру до выбора позы кисти.'
        elif task=='side':fact='Выбран перекрытый экземпляр. Полная рамка охватывает и скрытую часть.'
        elif task=='knight':fact='Стрелка направлена к морде. Угол измерен в системе доски.'
        elif task=='reserve':fact='Координаты основания относятся к поверхности стола.'
        else:fact='Вырезка из исходного кадра после поворота кисти.'
        masks={}
        for o in meta['objects']:
            k=o['id'];m=masks[k]={}
            if o['visible_box']:
                x,y,X,Y=o['visible_box']
                m['visible']=tint(ids[y:Y,x:X]==k,colors[k%6],65 if k==1 else 117)
            if o.get('full_box'):
                m['full']=tint(cv2.imread(str(d/f'full-{k}.png'),0)>0,(170,93,255),105)
        thumb=cv2.resize(cv2.imread(str(d/'input.png')),(104,104),interpolation=cv2.INTER_AREA)
        row['thumbs'][task]=encode(thumb,'.jpg')
        blocks.append(embed('d'+key,dict(meta=meta,rgb=png(d/'input.png'),ids=png(d/'ids.png'),edge=tint(edge,(133,70,255),255),source=preview,masks=masks,fact=fact)))
    catalog.append(row)
print(len(catalog),len(blocks),np.mean(stats,axis=0),np.min(stats,axis=0),np.max(stats,axis=0))
html=Path('work/inputs.html').read_text().replace('EMBEDDED',embed('catalog',catalog)+'\n'+'\n'.join(blocks))
assert len(catalog)==15 and len(blocks)==120
panel=embed('reference',get(Path('work/reference3/panel.json')))+Path('work/reference3.html').read_text()
html=html.replace('REFERENCE_PANEL',panel)
path=root/'model-inputs.html'
path.write_text(html)
print(path.stat().st_size)
