"""Generate a local chapter player from the verified movie index. No web server required."""
import json,sys,re,html
from angle_review import write as write_angles
from pathlib import Path


def build(root):
    write_angles(root)
    timing=json.loads((root/'verified.json').read_text())
    report=json.loads((root/'report.json').read_text())
    scores=json.loads((root/'score.json').read_text())['summary']
    if not report["success"] or scores['completed']!=50 or len(timing["streams"])!=5:
        raise ValueError("This page describes the complete game only")
    size=(root/'game6.mp4').stat().st_size
    if timing["streams"]["game6"]["bytes"]!=size:
        raise ValueError("Incomplete movie")
    def minutes(sec):
        m,s=divmod(round(sec),60)
        return f"{m} мин {s:02} с"
    moves=[]
    for i,c in enumerate(timing['chapters']):
        sec=c['start_s']
        label=re.sub(r'^\d+\.+\s*','',c['label']) if i<50 else 'Итог'
        number=str(i//2+1)+'.' if not i%2 and i<50 else ''
        m,s=divmod(int(sec),60)
        moves.append(f'<button data-t="{sec:.6f}" title="{m:02}:{s:02}"><small>{number}</small><b>{html.escape(label)}</b><time>{m:02}:{s:02}</time></button>')
    meta=[
      ('Полуходы',str(report["completed"])+' / 50'),
      ('Переносы',str(scores['transfers'])),
      ('Нажатия часов',str(scores['clock_confirmed'])+' / 50'),
      ('Симуляция с распознаванием',minutes(report['wall_s'])),
      ('Рендер и кодирование',minutes(timing['wall_s'])),
      ('Длительность записи',minutes(timing['video_s']))]
    cards=''.join(f'<div><span>{label}</span><strong>{value}</strong></div>' for label,value in meta)
    def mm(n):
        return f"{n:.2f}".replace(".",",")+" мм"
    metrics=(f"Все фигуры распознаны сразу в {scores['raw_exact']} позициях из {scores['observations']}. "
             "В остальных случаях помогла история ходов. Медианная ошибка центра основания составила "
             f"{mm(scores['base_xy_error_mm']['p50'])}. В 95% измерений она не превышала "
             f"{mm(scores['base_xy_error_mm']['p95'])}.")
    page="""<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Гукеш — Синдаров · Партия 6</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0e141a;color:#ecf0f3;font:16px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1580px,96%);margin:28px auto}h1{font-weight:550;font-size:clamp(24px,3vw,39px);line-height:1.2;letter-spacing:-.03em;margin:8px 0 20px}
header,footer,.controls{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header{color:#8bdbc5;font-weight:650;font-size:14px}a{color:#a7dfd2;text-decoration:underline;text-underline-offset:4px}
.player{display:grid;grid-template-columns:minmax(0,1fr) 320px;gap:22px}
video{width:100%;aspect-ratio:5 / 3;display:block;background:#080e11}
aside{min-height:0;display:grid;grid-template-rows:auto minmax(0,1fr);background:#141d24;border-radius:10px;overflow:hidden}
.grid,.title{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:3px}
.title{padding:10px 0;text-align:center;border-bottom:1px solid #29343c}
.grid{overflow:auto;align-content:start;height:0;min-height:100%;padding:5px}
button{color:#e2e7eb;cursor:pointer;border:none;background:#1a252d;border-radius:5px;padding:10px 7px;font:inherit}
.grid button{display:flex;gap:4px;align-items:center}
.grid button:last-child{grid-column:span 2}
time,small{font-size:12px;color:#90a2ae}time{margin-left:auto}
.grid button.on,button[aria-pressed=true]{background:#8ee4c8;color:#072e28}
.on time,.on small{color:#1d5346}button:hover{outline:1px solid #7bbbaa}
.controls{margin:14px 0 0}.controls button{padding:5px 13px}#now{margin-right:auto;font-size:19px}
.stats{margin:24px 0 10px;display:grid;grid-template-columns:repeat(6,1fr);gap:10px}
.stats div{border-top:1px solid #33434d;padding:12px 0;display:flex;flex-direction:column;justify-content:space-between}
.stats strong{font-weight:550;font-size:22px}.stats span,p,footer{font-size:14px;color:#aab8c3}
p{max-width:1000px}footer{margin:20px 0 32px}
@media(max-width:1050px){.player{grid-template-columns:minmax(0,1fr) 270px}.stats{grid-template-columns:repeat(3,1fr)}}
@media(max-width:800px){.player{grid-template-columns:1fr}aside{height:310px}main{margin:12px auto}.stats{grid-template-columns:repeat(2,1fr)}}
</style>
<main><header>SORBONNE　/　ISAAC SIM　·　15 кадр/с　·　4 камеры</header>
<h1>Гукеш — Синдаров　·　Партия 6</h1>
<section class="player"><div><video controls playsinline preload="metadata" src="game6.mp4"></video>
<div class="controls"><strong id="now">1. e4</strong>Скорость
<button data-v="1" aria-pressed="true">1×</button><button data-v="2">2×</button><button data-v="4">4×</button><button data-v="8">8×</button></div></div>
<aside><div class="title"><span>Белые</span><span>Чёрные</span></div><div class="grid">@buttons</div></aside></section>
<div class="stats">@stats</div>
<p>Выберите ход для перехода к его началу. Сверху показаны кисть и плечо, снизу левая и правая камеры. Время в видео соответствует движениям в симуляции. Вычислительные паузы не включены.</p>
<p>@accuracy</p>
<p>Начальная расстановка, доска и часы измерены на стенде. Робот играет за обе стороны по PGN. Прижим губок и переключение клавиши моделируются в PhysX. Значения усилия не калиброваны для реальной руки.</p>
<footer><a href="angles.html">Доворот коня</a><a href="game6.mp4">Открыть MP4</a><a href="report.json">Журнал партии</a><a href="score.json">Метрики</a><a href="verified.json">Проверка видео</a></footer>
</main><script>
const v=document.querySelector('video'),moves=Array.from(document.querySelectorAll('[data-t]')),grid=document.querySelector('.grid'),rate=document.querySelectorAll('[data-v]');
let index=-1;
function mark(){
 let n=0;while(n+1<moves.length&&Number(moves[n+1].dataset.t)<=v.currentTime+.001)n++;
 if(n===index)return;
 index=n;moves.forEach((b,j)=>b.classList.toggle('on',j===n));
 const b=moves[n],r=b.getBoundingClientRect(),box=grid.getBoundingClientRect();
 if(r.bottom>box.bottom||r.top<box.top)grid.scrollTop+=r.top-box.top-box.height/2;
 document.getElementById('now').textContent=(n===50?'':(Math.floor(n/2)+1)+(n%2?'… ':'. '))+b.querySelector('b').textContent;
}
moves.forEach(b=>b.onclick=()=>{v.currentTime=+b.dataset.t;mark();v.play().catch(()=>{});});
rate.forEach(b=>b.onclick=()=>{v.playbackRate=+b.dataset.v;rate.forEach(x=>x.setAttribute('aria-pressed',String(x===b)));});
v.addEventListener('timeupdate',mark);mark();
</script></html>"""
    (root/'index.html').write_text(page.replace('@buttons',''.join(moves)).replace('@stats',cards).replace('@accuracy',metrics))

if __name__=="__main__":build(Path(sys.argv[1]))
