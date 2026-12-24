from pathlib import Path
import json,base64,cv2,numpy as np,shutil,zipfile
out=Path('outputs/chess-design')
p=out/'sample'
url=lambda b:'data:image/png;base64,'+base64.b64encode(b).decode()
views=json.loads((p/'labels.json').read_text())['views']
for name,v in views.items():
 folder=p/name
 v['image']=url((folder/'geometry.png').read_bytes())
 ids=cv2.imread(str(folder/'ids.png'),0)
 for o in v['objects']:
  if 'symbol' not in o:continue
  x,y,X,Y=o['full_box']
  for k,mask,color in [('visible',ids==o['id'],[192,233,25,210]),('full',cv2.imread(str(folder/(str(o['id'])+'.png')),0)>0,[95,158,255,142])]:
   m=mask[y:Y+1,x:X+1]
   im=np.zeros((*m.shape,4),np.uint8)
   im[m]=color
   o[k]=url(cv2.imencode('.png',im)[1])
rows=''.join('<tr><td>'+s.replace('|','</td><td>')+'</td></tr>' for s in Path('work/states6.txt').read_text().splitlines())
camera='<p>В текущем play проверены 27 пар снимков. Кисть D405 даёт 1280 × 720, плечо D415 — 1920 × 1080. При записи запрашиваются 15 кадров/с. Две боковые D455 и дополнительная D415 пишутся в 640 × 480 с запросом 6 кадров/с, в MP4 возможны дубли. Для новой схемы нужны боковые 1280 × 800 с соответствующей калибровкой. Замерим одновременно доступную частоту, задержку и долю уникальных кадров по меткам времени. Для точной привязки сохраняем исходные кадры измерений до видеосжатия. Весь кадр можно уменьшить для поиска объектов, затем вырезать области из оригинала.</p>'
camera+='<aside>Требование к новой версии — полное RGB-разрешение на всех пяти камерах. Кисть 1280 × 720, обе плечевые по 1920 × 1080, обе боковые по 1280 × 800. Первые четыре калиброванных вида для геометрии — кисть, нижняя плечевая и две боковые. Дополнительную плечевую также сохраняем в полном размере. Для метрических измерений с неё потребуется собственная калибровка.</aside><p>Для каждого решения сохраняем кадры в исходном размере без дополнительного сжатия с потерями, ID камеры и кадра, время экспозиции и источник времени, параметры объектива, версию калибровки, преобразование в базу и связанные показания суставов. Эталон для обучения — эти же оригиналы. Вырезки, повороты и масштабы обратимо привязываем к их пиксельным координатам. Если полоса ограничена, уменьшаем частоту или снимаем полноразмерные серии в моменты наблюдения. Состояние «поток недоступен» включает и выдачу драйвером уменьшенного формата. Приёмка — прочитать реальные размеры и временные метки всех пяти одновременно, открыть сохранённые кадры, сверить пиксели с входом и сопоставить точность до и после уменьшения на одних сценах.</p>'
s=Path('work/design6.html').read_text().replace('<h3>Геометрия сцены</h3>','<h3>Потоки камер</h3>'+camera+'<h3>Геометрия сцены</h3>').replace('STATE_ROWS',rows).replace('B7_IMAGE',url((out/'b7.png').read_bytes())).replace('DATA_JSON',json.dumps(views,allow_nan=False))
(out/'design.html').write_text(s)
with zipfile.ZipFile(out/'sample.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in p.rglob('*'):
  if f.is_file():z.write(f,f.relative_to(p))
 z.writestr('README.txt','Four synthetic views after 5...Nc6. Each folder contains geometry.png (diagnostic RGB), ids.png (visible integer IDs, 0 background), and ID.png (isolated silhouette). See labels.json for camera matrices and targets. Side images rotated upright. No lens distortion. Board top ID 1. Clock parts have separate IDs. No physical motion. Errors use ideal labels. To reproduce from outputs/chess on macOS, place scripts in ../../work, compile clang -O3 -dynamiclib ../../work/depth.c -o ../../work/depth.dylib, create ../chess-design/sample and run sample6.py then box6.py using project Python. Requires local run 002213 and project assets.')
 for f in ['depth.c','sample6.py','box6.py','diagnose6.py']:z.write('work/'+f,'scripts/'+f)
with zipfile.ZipFile(out/'sample.zip') as z:assert z.testzip() is None
print(len(s),len(rows))
