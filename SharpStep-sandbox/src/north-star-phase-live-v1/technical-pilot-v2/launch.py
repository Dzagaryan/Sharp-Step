"""One technical native S6 branch with the production clock and affinities."""
import fcntl
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from launch import runner,base
runner.ROOT=here
if __name__=="__main__":
    with (base/"station.lock").open("a") as station:
        fcntl.flock(station,fcntl.LOCK_EX)
        runner.lane("live",0,1,[["edge-confirm-02","right","S6","stop"]])
