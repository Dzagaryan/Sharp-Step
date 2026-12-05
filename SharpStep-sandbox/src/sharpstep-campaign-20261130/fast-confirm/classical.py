from pathlib import Path
here=Path(__file__).resolve().parent
src=(here.parent/"restoration-confirm/classical.py").read_text()
exec(compile(src,str(here/"classical.py"),"exec"))
