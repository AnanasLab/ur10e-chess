"""Generate CSV, stand-alone HTML and an annotated figure from the actual wrist observations."""
from experiment import *
from PIL import Image,ImageFont,ImageDraw
import base64

def enc(img):
    return 'data:image/jpeg;base64,'+base64.b64encode(cv.imencode('.jpg',img,[1,94])[1]).decode()

def fr(s,n):
    return cv.imread(str(D/'frames'/(s['id']+'_'+n+'.jpg')))

def to_uv(s,pts,camname):
    m=np.linalg.solve(s[camname],s['B'])
    return cv.projectPoints(np.c_[pts,np.full(len(pts),.048)],cv.Rodrigues(m[:3,:3])[0],m[:3,3],K,dist)[0][:,0]

def axis(s,n,degrees,scale=1):
    points=labels(s)[n];key=['T','Tclose','Theld'][n]
    pts=ray(s,points,key);center=pts.mean(axis=0)
    a=np.deg2rad(degrees);unit=np.array([np.cos(a),np.sin(a)])
    half=scale*np.linalg.norm(pts[1]-pts[0])*.5*unit
    return to_uv(s,np.stack([center-half,center+half]),key)

def xyhull(v):
    uv=np.asarray(v['hull'])
    rays=(uv-K[:2,2])/K[[0,1],[0,1]]
    return cv.projectPoints(np.c_[rays,np.ones(len(rays))],np.zeros(3),np.zeros(3),K,dist)[0][:,0]

def crop(s,n):
    left,top,w=([592,312,96] if n==0 else [601,522,156])
    mat=fr(s,['view','pre','gripped'][n])[top:top+w,left:left+w]
    def points(x):return ((np.asarray(x)-[left-.5,top-.5])/w*400).round(2).tolist()
    return mat,points

def visual(s,ex,info):
    images=[]
    for n in range(3):
        m,pt=crop(s,n)
        a=refs(s)[n];g=s['axis_held'] if n==2 else s['axis']
        # Lines at closure are shown modulo 180 degrees for parallel jaws.
        item=dict(src=enc(m),manual=pt(labels(s)[n]),arm=pt(axis(s,n,a+wrap(g-a),1.24)))
        if n==0:
            item.update(det=pt(axis(s,n,info['det'],1.32)),alt=pt(axis(s,n,info['guess'],1.12)),
                        contour=pt(xyhull(ex['cost']['recorded'])),referenceContour=pt(xyhull(ex['cost']['manual'])))
        images.append(item)
    return images

def rows_out():
    data=json.load(open(D/'experiments.json'))
    replay=list(map(json.loads,open(D/'replay.jsonl')))
    variants=json.load(open(D/'variants.json'))
    edit=json.load(open(D.parent/'game6-20261212-final'/'edit.json'))
    report=[]
    for s in rows:
        uid=s['id']
        if 'job' not in s:continue
        ex=next(v for v in data if v['id']==uid)
        a,b,c=refs(s)
        g=s['axis'];z=np.degrees(s['view']['yaw'])
        guess=ex['guess'];s0=ex['cost']
        times=next(v for v in edit['segments'] if v['ply']==s['ply'])
        t=times['start']/15.
        sec=int(t)
        info=dict(id=uid,ply=s['ply'],san=s['san'],square=s['square'],kind='снятие' if uid in ['26','49'] else 'ход',
                knight=source_id(s),color='белый' if s['job']['symbol']=='N' else 'чёрный',
                time=f'{sec//60:02}:{sec%60:02}',start=t,ref=a,det=z,axis_error=wrap(z-a),direction_error=wrap(z-a,360),
                flip=bool(abs(wrap(z-a,360))>90),bias=s['job']['axis_deg'],planned=wrap(g-a),actual_axis=wrap(g),
                pre_ref=b,pre_error=wrap(g-b),held_ref=c,held_error=wrap(s['axis_held']-c),turn=wrap(c-b),
                guess=guess,alt_error=wrap(guess-a),alt_flip=bool(abs(wrap(guess-a,360))>90),
                replay_network=ex['net'],replay_cad=ex['cad'],no_prior=ex['edges'],
                cost_chosen=s0['recorded']['cost'],cost_ref=s0['manual']['cost'],gap=s['gap'],
                robot_delta=abs(wrap(g-z-s['job']['axis_deg'])),offset_mm=6*abs(np.sin(np.deg2rad(z-a)/2)),
                close_video_s=s['close'],pre_frame=round((s['close']-.31)*15),hold_frame=round((s['hold']-.13)*15),source=s['video'])
        info={k:(round(float(v),5) if isinstance(v,(float,np.floating)) else v) for k,v in info.items()}
        imgs=visual(s,ex,info)
        stack=cv.imread(str(D/'seq'/(uid+'.jpg')))
        seq=stack.reshape(6,300,7,300,3).transpose(0,2,1,3,4).reshape(-1,300,300,3)
        seq=seq[:,64:280,42:258]
        tiles=np.vstack([np.hstack(seq[i:i+7]) for i in range(0,42,7)])
        var={h:[v['angle'] for v in variants if v['id']==uid and v['condition']==h] for h in ['full','pixels','prior','center']}
        info['pre_id']=int(info['pre_frame']-round(s['close']*15)+29)
        info['held_id']=int(info['hold_frame']-round(s['close']*15)+29)
        report.append(dict(values=info,imgs=imgs,seq=enc(tiles),var=var))
    return report

def png(records):
    W,H=1550,1030
    img=Image.new('RGB',(W,H),'#111b24')
    d=ImageDraw.Draw(img)
    def tx(x,y,txt,size=28,c='#edf4f6',bold=False):
        f=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',size)
        d.text((x,y),txt,font=f,fill=c)
    mint='#56f2cd';amber='#ffba5d';alt='#adbdcc'
    tx(42,27,'Что видит робот при захвате коня',42,bold=True)
    tx(42,91,'Ручная разметка',25,mint,True);tx(280,91,'Угол из журнала',25,amber,True)
    tx(1265,42,'ПАРТИЯ  6     /     15',24,alt,True)
    for i,uid in enumerate(['10','15','08','26']):
        s=next(x for x in rows if x['id']==uid)
        item=next(r for r in records if r['values']['id']==uid)
        z=item['values'];x=42+i*375;y=158
        tx(x,y,z['san']+'   ·   '+z['square'],32,bold=True)
        a=item['imgs'][0]
        u=crop(s,0)[0]
        if z['color']=='чёрный':u=cv.LUT(u,np.uint8(np.clip((np.arange(256)/255)**.65*260,0,255)))
        im=Image.fromarray(cv.cvtColor(u,cv.COLOR_BGR2RGB)).resize((340,340),Image.Resampling.BICUBIC)
        img.paste(im,(x,y+57))
        for key,color in [('det',amber),('manual',mint)]:
            p,q=np.asarray(a[key])*.85+[x,y+57]
            v=(q-p)/np.linalg.norm(q-p);n=np.array([-v[1],v[0]])
            for stroke,col in [(7,'#16232d'),(4,color)]:
                d.line([tuple(p),tuple(q)],fill=col,width=stroke)
                for side in (-1,1):d.line([tuple(q),tuple(q-18*v+side*9*n)],fill=col,width=stroke)
        tx(x,y+418,'Ошибка оси  '+f"{abs(z['axis_error']):.1f}°".replace('.',','),27,amber,True)
        tx(x,y+463,{'10':'Чёрный конь на b8','15':'Белый конь на b1','08':'Морда и затылок наоборот','26':'Поправка хвата  −15°'}[uid],23,alt)
        for j in [1,2]:
            m=crop(s,j)[0]
            m=cv.LUT(m,np.uint8((np.arange(256)/255)**.70*255))
            im=Image.fromarray(cv.cvtColor(m,cv.COLOR_BGR2RGB)).resize((166,166),Image.Resampling.BICUBIC)
            img.paste(im,(x+174*(j-1),y+516))
        tx(x,y+701,'До сжатия',20,alt);tx(x+174,y+701,'После',20,alt)
        for j,key in enumerate(['pre_error','held_error']):
            tx(x+174*j,y+733,f"{abs(z[key]):.1f}°".replace('.',','),28,bold=True)
    tx(42,971,'Внизу — отклонение оси головы от положения поперечного хвата. Яркость тёмных деталей повышена.',23,alt)
    img.save(D/'summary.png')

if __name__=='__main__':
    records=rows_out()
    with (D/'angles.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0]['values'].keys())
        writer.writeheader()
        writer.writerows(x['values'] for x in records)
    fail=enc(cv.resize(fr(next(s for s in rows if s['id']=='38a'),'view'),(720,405)))
    html=(HERE/'report.html').read_text().replace('@@DATA@@',json.dumps(records,ensure_ascii=False)).replace('@@FAIL@@',fail)
    (D/'index.html').write_text(html)
    png(records)
