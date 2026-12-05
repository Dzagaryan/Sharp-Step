"""Derive the new actor from the immutable First implementation and require every hunk to match."""
from pathlib import Path
here=Path(__file__).resolve().parent
s=(here.parent/'paced-host/replay.py').read_text()
def swap(a,b):
    global s
    assert s.count(a)==1,(a,s.count(a))
    s=s.replace(a,b)
swap('from io_process import CLOCK, COMMAND',"sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'paced-host'))\nfrom io_process import CLOCK, COMMAND")
swap("str(HERE/'io_process.py')","str(HERE.parent/'paced-host/io_process.py')")
swap('def run(route,mode,block):','def run(route,mode,policy):')
swap("HERE/'runs'/str(block)/route/mode","HERE/'runs'/policy/route/mode")
swap('features={};selected_images={}','features={};selected_images={};revisions=[];holds=[]')
swap('if i>last_id:\n            images[i]=img','if i>=last_id:\n            images[i]=img')
swap('                for old in list(images):','                for old in list(images):')
swap('                    if old<=i:del images[old]','''                    if old<i or (old==i and last_arm):del images[old]
            elif last_id>=0:
                i=last_id
                wait_newer=(i+1<nc and now>=epoch+round(closes[i+1]*1e9))
                age=(now-epoch)/1e9-centers[i]
                ready=i in images
                row=dict(tick=tick,i=i,actor_poll_ns=now,age_s=age,newer_source_due=wait_newer,
                         optional_buffer_received=ready,prior_arm=last_arm)
                if last_arm==0 and not wait_newer and age<=1/30 and ready and policy=='Revise':
                    u=features[i]['u']
                    if u is not None:
                        last_arm={'RGB':1,'Gyro':2}[mode]
                        last_yaw=float(np.clip(-2.4*(u-250.)/276.,-.7,.7))
                        selected_images[i]=images.pop(i)
                        revisions.append(dict(i=i,tick=tick,source=mode,actor_poll_ns=now,chosen_u=u,
                                              selected_sha256=features[i]['got_sha'],photon_u=jobs[i]['u']))
                holds.append(row)''')
swap('mode=mode,route=route,block=block,epoch=epoch','mode=mode,route=route,policy=policy,epoch=epoch')
swap('imu=packets,first_use=trace','imu=packets,first_use=trace,revisions=revisions,holds=holds')
swap("p.add_argument('block',type=int)","p.add_argument('policy',choices=['First','Revise'])")
swap('run(z.route,z.mode,z.block)','run(z.route,z.mode,z.policy)')
(here/'runner.py').write_text(s)
