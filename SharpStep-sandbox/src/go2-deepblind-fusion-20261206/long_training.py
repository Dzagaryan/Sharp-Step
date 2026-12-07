"""Matched convergence control under identical data with a longer optimization schedule."""
import optical_screen
from calibrated_motion import DevelopmentInputs, GeometryInputs, configure, archive_state, ARMS,SEED
if __name__=="__main__":
    configure()
    optical_screen.STEPS=4800
    optical_screen.CHECKS=(600,1200,2400,3600,4800)
    train=DevelopmentInputs("train");val=GeometryInputs("validation");init=archive_state()
    for arm in ARMS:optical_screen.trial2("usr",arm,SEED,train,val,init,role="long-budget")
