from pathlib import Path
here=Path(__file__).resolve().parent
origin=here.parent/"twist-forecast/native.py"
code=origin.read_text()
needle='    rec=Recorder(row["packet"])'
replacement='''    class SupervisedRecorder(Recorder):
        def steer_twist(self,t,default):
            requested=super().steer_twist(t,default)
            pkt=row["packet"]
            if row["branch"]=="cancel" and pkt["apply_sim_s"]-1e-9<=t<pkt["end_sim_s"]-1e-9:
                return row["baseline"]
            return requested
    rec=SupervisedRecorder(row["packet"])'''
assert code.count(needle)==1
exec(compile(code.replace(needle,replacement),str(here/"native.py"),"exec"))
