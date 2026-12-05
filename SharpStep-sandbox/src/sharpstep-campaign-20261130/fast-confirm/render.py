from pathlib import Path
here=Path(__file__).resolve().parent
src=(here.parent/"restoration-confirm/render.py").read_text()
exec(compile(src,str(here/"render.py"),"exec"))
