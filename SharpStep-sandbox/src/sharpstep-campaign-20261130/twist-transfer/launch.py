from pathlib import Path
here=Path(__file__).resolve().parent
src=here.parent/"twist-forecast/launch.py"
exec(compile(src.read_text(),str(here/"launch.py"),"exec"))
