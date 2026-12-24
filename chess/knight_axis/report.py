"""Build the standalone visual comparison and the CSV used in the report."""
from pathlib import Path
import cv2 as cv,numpy as np,base64,json,csv
def e(a,b):
    return abs((a-b+90)%180-90)
def deg(d,n=2):
    return f'{d:.{n}f}'.replace('.',',')+'°'
def imgdata(x):
    return 'data:image/png;base64,'+base64.b64encode(cv.imencode('.png',x)[1]).decode()
def jpg(path):
    return 'data:image/jpeg;base64,'+base64.b64encode(Path(path).read_bytes()).decode()
def rendered(image,z):
    # The origin is deliberately shared. This plot compares angles only.
    a='<svg viewBox="0 0 80 80" aria-label="Оси в системе доски"><image width="80" height="80" href="'+imgdata(image[16:96,16:96])+'"/>'
    for k,r,colour,dash in [('logged',36,'#ff815e','3 1.4'),('old',39,'#29e3cc',''),('ref',33,'#ffffff','1.1 1.5')]:
        angle=-(z[k]%180)
        a+=f'<g class="{k}" transform="rotate({angle:.4f} 40 40)">'
        for width,clr in ((1.38,'#0b1325'),(.76,colour)):
            a+=f'<path d="M{40-r} 40h{r*2}" fill="none" stroke="{clr}" stroke-width="{width}" stroke-dasharray="{dash or "none"}"/>'
        for x in [40-r,40+r]:
            a+=f'<circle cx="{x}" cy="40" r=".98" fill="{colour}" stroke="#0c1a21" stroke-width=".34"/>'
        a+='</g>'
    return a+'</svg>'
def build():
    full=json.load(open('full.json'))
    X=np.load('eval.npy')
    M=json.load(open('metrics.json'))
    extra=json.load(open('additional.json'))
    bench=json.load(open('bench.json'))
    groups={'game':'Шестая партия','outside':'Другие запуски'}
    cards={g:[] for g in groups}
    with open('comparison.csv','w',encoding='utf-8-sig',newline='') as f:
        out=csv.writer(f)
        out.writerow(['group','id','move_square','frame','manual_deg','live_log_deg','same_frame_cad_deg','axis_net_deg','axis_net_central_deg','live_error_deg','cad_error_deg','axis_net_error_deg','central_error_deg','manual_before_close_deg','axis_net_error_vs_close_deg','run','stamp'])
        for i,z in enumerate(full):
            main=z['mode']=='view'
            a=z['ref'];b=z['old'];v=z['logged']
            seq=[a,v if main else None,z.get('cad'),b,z['central']]
            row=[round(d%180,3) if d is not None else '' for d in seq]
            row+=[round(e(d,a),3) if d is not None else '' for d in seq[1:]]
            before=z.get('refpre')
            row+=([round(before%180,3),round(e(before,b),3)] if before is not None else ['',''])
            out.writerow([z['group'],z['id'],z['name'].strip(),z['mode']]+row+[z['run'],z['stamp']])
            if not main:continue
            label=z['name'].strip()
            if z['group']=='outside':label=z['id']+' · '+label
            symbol='♘' if z['symbol']=='N' else '♞'
            raw=deg(e(v,a),1)
            pred=deg(e(b,a),1)
            tooltip=f'Разметка {deg(a%180)} · запись {deg(v%180)} · сеть {deg(b%180)}'
            css='down' if e(b,a)<e(v,a) else 'up'
            card=f'<article class="{css}"><header><b>{label}</b><span>{symbol}</span></header>{rendered(X[i],z)}<div class="numbers"><em>{raw}</em><span>→</span><strong>{pred}</strong></div><div class="sub">{tooltip}</div></article>'
            cards[z['group']].append(card)
    table=''
    for title,key in [('В игре, по журналу','logged-ref'),('Прежний алгоритм на JPEG','cad-ref'),('Сеть на рендерах','old-ref'),('Сеть на упрощённой синтетике','central-ref'),('Фотошаблоны из этой же партии','guess-ref')]:
        s=extra[key]
        table+=f'<tr class="{"best" if key=="old-ref" else ""}"><td>{title}</td><td>{deg(s["mae"])}</td><td>{deg(s["med"])}</td><td>{deg(s["worst"])}</td><td>{s["gt5"]} / 15</td></tr>'
    sections=''
    for g,title in groups.items():
        note='Для каждого захвата показаны абсолютные ошибки по журналу и по новой сети. Углы отсчитываются от оси a → h против часовой стрелки.' if g=='game' else 'Четыре наблюдения из трёх других запусков. Здесь только белые кони. Набор не отражает всё разнообразие позиций.'
        sections+=f'<h2>{title}</h2><p>{note}</p><div class="tiles">{"".join(cards[g])}</div>'
    tpl=Path('layout.html').read_text()
    for k,v in {'sections':sections,'rows':table,'render':jpg('old.jpg'),'center':jpg('central.jpg'),'gpu':deg(bench['latency']['median'])[:-1],'mae':deg(M['game']['old']['mae']),'prev':deg(M['game']['logged']['mae']),'peak':deg(M['game']['old']['worst'])}.items():
        tpl=tpl.replace('@@'+k+'@@',v)
    assert '@@' not in tpl
    Path('index.html').write_text(tpl)
if __name__=='__main__':build()
