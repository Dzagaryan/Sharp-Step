from pathlib import Path
here=Path(__file__).resolve().parent
src=(here.parent/"restoration-confirm/acquire.py").read_text()
assert src.count("98800")==1
exec(compile(src.replace("98800","98910"),str(here/"acquire.py"),"exec"))
