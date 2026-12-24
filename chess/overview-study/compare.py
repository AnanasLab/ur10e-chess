from test_pose import *
from view import predict,model
from score12 import diff
from PIL import Image,ImageDraw
from replay import font
import geometry
canvas=Image.new('RGB',(1600,1010),'#101924');g=ImageDraw.Draw(canvas)
for col,(name,cam) in enumerate([('Сейчас',old),('Ниже на 24 см',T)]):
 geometry.cams['wrist']['T']=(B@cam).tolist()
 g.text((20+col*800,12),name+f"   /   {pitch(cam):.0f} пикс. на клетку",font=font(31,True),fill='white')
 for row,i in enumerate([0,135]):
  path=out/f'lower{i}.jpg' if col else W/f'latchCross{0 if not i else 136:02}-wrist.jpg'
  im=cv2.imread(str(path))[:,:,::-1].copy()
  b=chess.Board()
  if i:
   for move in moves:b.push(move)
  pieces=predict.decode(predict.logits(im,B,model('video')))
  print(name,i,diff(b,dict(pieces=pieces)))
  canvas.paste(Image.fromarray(im).resize((784,441)),(8+800*col,68+450*row))
g.text((20,974),'Рендер Cycles   ·   Начало и конец 11-й партии   ·   Одинаковое разрешение камеры 1280 × 720',font=font(21),fill='#b7d5da')
canvas.save(out/'comparison.jpg',quality=95)
