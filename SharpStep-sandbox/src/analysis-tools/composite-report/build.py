from pathlib import Path
import cairo, gi, html, re, json, shutil, subprocess, sys
gi.require_version('Pango','1.0')
gi.require_version('PangoCairo','1.0')
from gi.repository import Pango, PangoCairo
from markdown_it import MarkdownIt
D=Path(__file__).parent
ROOT=Path(__file__).resolve().parents[2]
EX=ROOT/'exports'
RUN=ROOT/'projects/SharpStep-sandbox/runs'
A=RUN/'four-stage-rates-optics-v1/README.md'
B=RUN/'four-stage-pre-post-cross-v1/README.md'
C=next(EX.glob('*DeepBlind-команды-*.pdf')); E=next(EX.glob('*DeepBlind-сигналы-*.pdf'))
for orig,copy in [(C,D/'dec5.pdf'),(E,D/'dec6.pdf')]:
    if not copy.exists(): shutil.copyfile(orig,copy)
def pgcount(path):
    return int(re.search(r'^Pages:\s*(\d+)',subprocess.check_output(['pdfinfo',str(path)],text=True),re.M)[1])
qtool=[sys.executable,str(D/'qtool.py')]
def q(*args): return subprocess.check_output(qtool+list(map(str,args)))
W,H=595.28,841.89
L=43; WIDTH=W-2*L; TOP=63
NAVY='#152b39'; INK='#20313a'; TEAL='#126657'; MUTE='#49636e'; PALE='#e8f3f0'; LINE='#c4d6d6'
esc=html.escape
surf=cairo.PDFSurface(str(D/'new.pdf'),W,H); ctx=cairo.Context(surf)
def col(c): ctx.set_source_rgb(*[int(c[i:i+2],16)/255 for i in [1,3,5]])
def box(x,y,w,h,c): col(c);ctx.rectangle(x,y,w,h);ctx.fill()
def layout(mark,size,width,family='Noto Sans',weight=400):
    lay=PangoCairo.create_layout(ctx)
    desc=Pango.FontDescription();desc.set_family(family);desc.set_absolute_size(round(size*Pango.SCALE));desc.set_weight(Pango.Weight.BOLD if weight >= 650 else Pango.Weight.SEMIBOLD if weight >= 550 else Pango.Weight.NORMAL)
    lay.set_font_description(desc);lay.set_markup(mark,-1);lay.set_width(round(width*Pango.SCALE));lay.set_wrap(Pango.WrapMode.WORD_CHAR);lay.set_spacing(round(size*.12*Pango.SCALE))
    return lay
def draw(mark,x,y,w,size=10,color=INK,weight=400,render=True,family='Noto Sans',links=None):
    lay=layout(mark,size,w,family,weight);height=lay.get_size()[1]/Pango.SCALE
    if render:
        col(color);ctx.move_to(x,y);PangoCairo.show_layout(ctx,lay)
        if links:
            for start,end,uri in links:
                lines={}
                tt=lay.get_text().encode()
                for match in re.finditer(rb'[\x00-\x7e\xc0-\xf7]',tt[start:end]):
                    p=lay.index_to_pos(start+match.start())
                    r=lines.setdefault(p.y,[p.x,p.x+p.width,p.height]);r[0]=min(r[0],p.x);r[1]=max(r[1],p.x+p.width)
                for yy,(x1,x2,hh) in lines.items():
                    record_link([x+x1/1024,y+yy/1024,x+x2/1024,y+(yy+hh)/1024],uri)
    return height
linklist=[];pnum=0
def record_link(rect,dest): linklist.append((pnum+1,rect,dest))
def header(section):
    draw('SharpStep   /   Unitree Go2',L,23,240,9,TEAL,650)
    draw(section,352,23,208,8.5,MUTE)
    box(L,47,WIDTH,.7,LINE)
def footer(num):
    box(L,H-40,WIDTH,.6,LINE)
    draw('SharpStep   ·   Эксперименты с камерой Go2',L,H-31,340,8,MUTE)
    draw(str(num),W-L-24,H-33,24,10,TEAL,650)
def finish():
    global pnum
    footer(pnum+1);ctx.show_page();pnum+=1
def rich(tok,base):
    s='';raw='';links=[];active=None
    for t in tok.children or []:
        if t.type=='link_open':
            url=t.attrGet('href');url=url if '://' in url else (base/url).resolve().as_uri()
            active=(len(raw.encode()),url);s+='<span foreground="'+TEAL+'">'
        elif t.type=='link_close':
            s+='</span>'
            if active: links.append((active[0],len(raw.encode()),active[1]));active=None
        elif t.type in ('strong_open','strong_close','em_open','em_close'):
            s+={'strong_open':'<b>','strong_close':'</b>','em_open':'<i>','em_close':'</i>'}[t.type]
        else:
            c=' ' if t.type in ('softbreak','hardbreak') else t.content
            raw+=c
            s+=('<tt>'+esc(c)+'</tt>') if t.type=='code_inline' else esc(c)
    return s,links
def blocks(path):
    t=MarkdownIt().enable('table').parse(path.read_text());out=[]
    for i,k in enumerate(t):
        if k.level or not k.map:continue
        if k.type in ('heading_open','paragraph_open'):
            m,ln=rich(t[i+1],path.parent);out.append((k.tag,m,ln))
        elif k.type=='fence':out.append(('code',k.content.rstrip(),None))
        elif k.type=='table_open':
            rows=[];j=i+1
            while t[j].type!='table_close':
                if t[j].type=='tr_open':rows.append([])
                if t[j].type=='inline':rows[-1].append(rich(t[j],path.parent)[0])
                j+=1
            out.append(('table',rows,None))
    return out
def renderblock(b,y,render=True):
    typ,m,ln=b
    if typ=='table':
        n=len(m[0]); sizes={4:[.29,.29,.21,.21],2:[.25,.75],7:[.13,.14,.12,.15,.13,.16,.17],6:[.21,.17,.13,.15,.15,.19],5:[.19,.24,.21,.17,.19]}[n]
        if n==7 and 'Доля PRE' in m[0]:sizes=[.14,.18,.16,.085,.17,.085,.18]
        if n==7 and 'RAW: PRE' in m[0]:sizes=[.16,.13,.13,.16,.16,.13,.13]
        widths=[z*WIDTH for z in sizes]
        for j,row in enumerate(m):
            fs=9.0 if n in (2,5) else 8.5; pad=4.5; wt=650 if j==0 else 400
            hs=[draw(cell,0,0,w-2*pad,fs,weight=wt,render=False) for w,cell in zip(widths,row)]
            h=max(hs)+7
            if render:
                box(L,y,WIDTH,h,TEAL if j==0 else ('#eef4f3' if j%2==1 else '#ffffff'))
                x=L
                for cell,w in zip(row,widths):
                    draw(cell,x+pad,y+3,w-2*pad,fs,'#ffffff' if j==0 else INK,wt);x+=w
                box(L,y+h-.4,WIDTH,.4,LINE)
            y+=h
        return y+10
    if typ=='code':
        sz=8.1
        h=draw(esc(m),L+9,0,WIDTH-18,sz,render=False,family='DejaVu Sans Mono')
        if render:
            box(L,y,WIDTH,h+14,'#eff3f4');draw(esc(m),L+9,y+6,WIDTH-18,sz,family='DejaVu Sans Mono')
        return y+h+24
    sz,wt,pre,post,color={'h1':(21,670,0,13,NAVY),'h2':(15,640,4,7,NAVY),'p':(10.3,400,0,9,INK)}[typ]
    return y+pre+draw(m,L,y+pre,WIDTH,sz,color,wt,render,links=ln)+post
sect=[('Построчное считывание',blocks(A),[(1,6),(7,12),(13,19),(20,26)]),('Датчики до и после съёмки',blocks(B),[(1,6),(7,13),(14,18)])]
groups=[]
for name,bb,spans in sect:
    pages=[]
    for lo,hi in spans:
        chunk=[]; y=TOP
        for b in bb[lo-1:hi]:
            h=renderblock(b,0,False)
            if chunk and y+h>H-53:
                if chunk[-1][0] in ('h1','h2'):
                    carry=chunk.pop();pages.append(chunk);chunk=[carry];y=TOP+renderblock(carry,0,False)
                else:pages.append(chunk);chunk=[];y=TOP
            chunk.append(b);y+=h
        if chunk:pages.append(chunk)
    groups.append((name,pages))
starts=[2,2+len(groups[0][1])]
n1,n2=pgcount(D/'dec5.pdf'),pgcount(D/'dec6.pdf')
starts += [starts[1]+len(groups[1][1])];starts += [starts[2]+n1]
total=starts[-1]+n2-1
# Opening brief and contents
header('Сводный отчёт   /   6 декабря 2026')
y=66
y+=draw('Rolling shutter, команды<br/>и восстановление кадра'.replace('<br/>','\n'),L,y,WIDTH,27,NAVY,680)+11
y+=draw('Результаты экспериментов на симулированном Go2',L,y,WIDTH,13.2,MUTE)+23
def takeaway(title,body,y):
    ht=draw(esc(title),L+13,y,WIDTH-13,12.5,NAVY,640)
    hb=draw(esc(body),L+13,y+ht+3,WIDTH-13,10.6,INK)
    box(L,y+3,2,ht+hb,TEAL)
    return y+ht+hb+17
y=takeaway('Что дало выравнивание строк','При адаптивной выдержке в варианте с прогнозом по командам выравнивание подняло PSNR с 29,119 до 29,704 дБ. Полное восстановление дало 30,119 дБ на тех же 240 кадрах.',y)
y=takeaway('Что изменили датчики при 200 Гц','На кадрах с одинаковым выбором выдержки добавление показаний IMU, энкодеров и датчиков контакта в прогноз после съёмки повысило PSNR с 30,119 до 30,377 дБ.',y)
y=takeaway('Каким путём команды помогли DeepBlind','В тесте 5 декабря на 927 кадрах с сильным движением команды только в предикторе снизили MSE на 0,019%. При прямой подаче в деблюрер оценка составила 0,001%, а 95%-й интервал включал ноль.',y)
y=takeaway('Что показал тест полной модели','В серии 6 декабря на 4059 кадрах с сильным движением полная модель снизила MSE на 0,082% относительно лучшей выбранной RGB-модели. 95%-й интервал по 24 семействам маршрутов составил 0,028–0,132%.',y)
y+=4
y+=draw('Оглавление',L,y,WIDTH,17,NAVY,650)+8
titles=['Rolling shutter и частоты датчиков','Датчики при выборе выдержки и при восстановлении','Команды в предикторе и в DeepBlind','Траектория, команды и показания датчиков в DeepBlind']
notes=['Построчное считывание 8 мс · 36 профилей','Построчное считывание · сравнение PRE и POST','Глобальный затвор · 5 декабря','Глобальный затвор · 6 декабря']
for i,(title,desc,start) in enumerate(zip(titles,notes,starts)):
    end=(starts[i+1]-1) if i<3 else total
    box(L,y,WIDTH,.6,LINE)
    draw(esc(title),L,y+5,WIDTH-64,11,NAVY,600)
    draw(esc(desc),L,y+23,WIDTH-64,8.7,MUTE)
    draw(f'{start}–{end}',W-L-45,y+10,45,11,TEAL,650)
    record_link([L,y,W-L,y+38],start);y+=39
assert y< H-44, y
finish()
for sname,pages in groups:
    for pp in pages:
        header(sname);y=TOP
        for b in pp:y=renderblock(b,y)
        assert y<=H-48, (sname,y)
        finish()
surf.finish()
q('--empty','--pages',D/'new.pdf',D/'dec5.pdf',D/'dec6.pdf','--',D/'combined.pdf')
# Add internal section bookmarks and cover navigation using qpdf's object update format.
data=json.loads(q('--json','--json-key=pages','--json-key=qpdf','--json-stream-data=none',D/'combined.pdf'))
meta,objs=data['qpdf']
pgrefs=[p['object'] for p in data['pages']]
assert len(pgrefs)==total
changed={};last=meta['maxobjectid']
def new(value):
    global last
    last+=1;r=f'{last} 0 R';changed['obj:'+r]={'value':value};return r
def get(r):return objs['obj:'+r]['value']
def change(r):return changed.setdefault('obj:'+r,{'value':dict(get(r))})['value']
def dest(n):return [pgrefs[n-1],'/Fit']
outline=new({});bookmarks=[]
for title,p in zip(['Сводка и оглавление']+titles,[1]+starts):
    bookmarks.append(new({'/Parent':outline,'/Title':'u:'+title,'/Dest':dest(p)}))
for i,r in enumerate(bookmarks):
    dct=changed['obj:'+r]['value']
    if i:dct['/Prev']=bookmarks[i-1]
    if i<len(bookmarks)-1:dct['/Next']=bookmarks[i+1]
changed['obj:'+outline]['value']={'/Type':'/Outlines','/Count':len(bookmarks),'/First':bookmarks[0],'/Last':bookmarks[-1]}
catalog=change(objs['trailer']['value']['/Root'])
catalog['/Outlines']=outline
for page,rect,url in linklist:
    rect=[rect[0],H-rect[3],rect[2],H-rect[1]]
    annot={'/Type':'/Annot','/Subtype':'/Link','/Border':[0,0,0],'/Rect':rect}
    if isinstance(url,int):annot['/Dest']=dest(url)
    else:annot['/A']={'/S':'/URI','/URI':'u:'+url}
    change(pgrefs[page-1]).setdefault('/Annots',[]).append(new(annot))
trailer=dict(objs['trailer']['value'])
trailer['/Info']=new({'/Title':'u:SharpStep Go2 — rolling shutter, команды и восстановление кадра','/Subject':'u:Результаты четырёх экспериментов, ноябрь — декабрь 2026'})
changed['trailer']={'value':trailer}
meta['maxobjectid']=last
patch=D/'update.json';patch.write_text(json.dumps({'qpdf':[meta,changed]},ensure_ascii=False))
out=D/'final.pdf';q(D/'combined.pdf','--update-from-json='+str(patch),out);q('--check',out)
print('Section starts:',starts,'Total:',total,'November pages:',[[[b[0] for b in p] for p in pages] for _,pages in groups])
