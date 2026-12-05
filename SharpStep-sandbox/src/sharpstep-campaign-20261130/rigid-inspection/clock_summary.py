"""Wall measurements from the separate instrumented native replicas. No task outcomes."""
from setup import D,read,write
from geometry_checks import distribution
def report():
    outputs={}
    for mode in ('visual72','gyro72','plan'):
        root=D/'clock'/mode/'vision';raw=read(root/'wall.json');audit=read(root/'audit.json')
        fields={'native_center_to_copy_ms':[],'post_render_to_copy_ms':[],'synthesis_and_detection_ms':[],'steering_total_ms':[],'copy_to_recv_ms':[],'copy_to_ack_ms':[],'sim_center_to_write_ms':[]}
        for q in list(raw['images'].values()):fields['synthesis_and_detection_ms'].append((q[1]-q[0])*1e-6)
        for q in raw['writes']:
            if not .62-1e-10<=q['sim_apply']<=1.48+1e-10 or q['frame']<0:continue
            fields['native_center_to_copy_ms'].append((q['copy_recv']-q['center_host'])*1e-6)
            fields['post_render_to_copy_ms'].append((q['copy_recv']-q['image_closed_host'][1])*1e-6)
            fields['steering_total_ms'].append((q['decision_end']-q['decision_start'])*1e-6)
            fields['copy_to_recv_ms'].append((q['copy_recv']-q['copy_send'])*1e-6)
            fields['copy_to_ack_ms'].append((q['ack_received']-q['copy_send'])*1e-6)
            fields['sim_center_to_write_ms'].append(1000*(q['sim_apply']-audit['images'][q['frame']]['center']))
        outputs[mode]={k:distribution(v) for k,v in fields.items()}
    write(D/'clock'/'summary.json',outputs)
if __name__=='__main__':report()
