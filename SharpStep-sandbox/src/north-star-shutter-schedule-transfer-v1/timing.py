import math
PRIMARY=(10,10,2,2,2,2,2,2,2,20,20,20)
SECONDARY=(2,2,2,2,2,2,2,2,2,10,20,20)
def exposure(frame,clock_s,packet,pattern):
    if packet is None or packet['sim_s']>clock_s+1e-12:return 8
    start=math.floor(30*float(packet['packet']['apply_sim_s'])-.5+1e-10)
    offset=frame-start
    return pattern[offset] if 0<=offset<12 else 8
