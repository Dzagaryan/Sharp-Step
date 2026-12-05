"""Static scientific interval plot; all coordinates are on one common px192 axis."""
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
here=Path(__file__).resolve().parent;r=json.loads((here/'results.json').read_text())['results']
domains=[('test','high','TEST, интенсивные'),('test','all','TEST, все'),('validation','high','Validation, интенсивные'),('validation','all','Validation, все')]
methods=[('sharp','.','Резкий эталон','#365987'),('FastC','s','FastC','#ac4a24'),('NetC','d','NetC','#227159')]
im=Image.new('RGB',(1380,690),'white');d=ImageDraw.Draw(im)
fd=Path('/usr/share/fonts/truetype/dejavu')
reg=lambda v:ImageFont.truetype(str(fd/'DejaVuSans.ttf'),v)
bold=lambda v:ImageFont.truetype(str(fd/'DejaVuSans-Bold.ttf'),v)
d.text((28,23),'Достижимая и фактически восстановленная точность при GS20',font=bold(30),fill='#152633')
d.text((30,72),'Парные средние по физическим траекториям и 95%-е t-интервалы',font=reg(22),fill='#3b484f')
left,right=304,1325
xmin,xmax=-.2,.56
def xp(v):return left+(v-xmin)/(xmax-xmin)*(right-left)
top,bot=134,494
for x in [-.2,-.1,0,.1,.2,.3,.4,.5]:
    xx=xp(x);d.line((xx,top,xx,bot),fill='#dce1e5' if x else '#414b52',width=1 if x else 2)
    d.text((xx,bot+14),str(x).replace('.',','),font=reg(18),anchor='mt',fill='#38444c')
for y in range(top,bot,12):d.line((xp(.02),y,xp(.02),min(y+6,bot)),fill='#786688',width=3)
def mark(x,y,m,col):
    if m=='.':d.ellipse((x-6,y-6,x+6,y+6),fill=col)
    if m=='s':d.rectangle((x-5,y-5,x+5,y+5),fill=col)
    if m=='d':d.polygon([(x,y-7),(x+7,y),(x,y+7),(x-7,y)],fill=col)
for j,(split,region,label) in enumerate(domains):
    yy=top+36+j*88
    d.text((left-22,yy),label,font=reg(22),fill='#27363f',anchor='rm')
    for k,(method,shape,_,col) in enumerate(methods):
        v=r[split][region]['contrasts'][method+' vs raw']['epe'];a,b=v['ci95'];p=v['mean'];y=yy+17*(k-1)
        assert a>=xmin and b<=xmax,(split,region,method,a,b)
        d.line((xp(a),y,xp(b),y),fill=col,width=3)
        for x in (xp(a),xp(b)):d.line((x,y-5,x,y+5),fill=col,width=2)
        mark(xp(p),y,shape,col)
d.text(((left+right)/2,549),'Уменьшение ошибки конечной точки относительно raw, px192',font=reg(21),fill='#26343a',anchor='mm')
for x,(m,shape,label,col) in zip((170,467,663),methods):
    mark(x,624,shape,col);d.text((x+15,624),label,font=reg(21),fill='#29343b',anchor='lm')
for x0 in (844,855,866):d.line((x0,624,x0+6,624),fill='#786688',width=3)
d.text((884,624),'Цель +0,020 px192',font=reg(21),fill='#29343b',anchor='lm')
im.save(here/'gs20-motion-and-epe.png')
