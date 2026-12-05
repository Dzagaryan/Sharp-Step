from acquire import *
import subprocess,json
def filebudget(ride):
    src=io.CACHE/ride/'img_left.mp4'
    proc=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','packet=pts,size','-of','json',str(src)],capture_output=True,check=True)
    pk=sorted(json.loads(proc.stdout)['packets'],key=lambda x:int(x['pts']));sz=np.array([int(a['size']) for a in pk]);d,rig=io.info(ride)
    assert len(sz)==len(d['left_t'])
    design=io.read(P/'design.json')[ride];rows=[]
    for w in design:
        for j,q in enumerate(w['packets']):
            if j<4:continue
            rows.append([len(q),sz[q[-1]],sz[q].sum()])
    a=np.array(rows)
    return dict(packets_all_camera=len(sz),endpoint_bytes_nominal_rgb=480*364*3,dense_decoded_bytes=a[:,0].mean()*480*364*3,mean_reads=a[:,0].mean(),stream_source=list(rig['shape']),mean_compressed_bytes_for_selected_endpoint=a[:,1].mean(),mean_compressed_bytes_for_dense=a[:,2].mean(),ratio_by_compressed_size=a[:,2].sum()/a[:,1].sum())
if __name__=='__main__':io.write(P/'read-budget.json',{r:filebudget(r) for r in ('short','long')})
