"""Combine independent training seeds within families and cluster-bootstrap paired route families."""
import collections
import csv
import json
import numpy as np
from study_data import HERE, write_rows, ARMS
from screen import SEEDS

GROUPS=("strong","quiet","all","return_path","relative_curvature","cmd_change","cmd_response","cmd_near_contact","impact","support_change","joint_gap",
       "strong_cmd_response","strong_cmd_near_contact","strong_impact","strong_support_change","strong_joint_gap")
def member(row,group):
    if group=="all":return True
    if group.startswith("strong_"):return bool(int(row["strong"]) and int(row[group[7:]]))
    return bool(int(row[group]))
def pooled_scores(root,labels):
    out={}
    for folder in sorted(root.glob("*")):
        if not (folder/"profile.json").exists():continue
        arch,arm,seed=folder.name.rsplit("-",2)
        for file in sorted(folder.glob("*.csv")):
            key=(arch,arm,int(seed),file.stem)
            with file.open() as f:
                rows=list(csv.DictReader(f))
            assert len(rows)==len(labels)
            values=collections.defaultdict(list)
            for record in rows:
                lab=labels[record["route"],int(record["frame"])]
                family=lab["family"];assert family==record["family"]
                scores=[float(record["mse"])]
                if record["psnr"]:scores.extend((float(record["psnr"]),float(record["ssim"])))
                for group in GROUPS:
                    if member(lab,group):values[group,family].append(scores)
            out[key]={k:np.mean(v,axis=0) for k,v in values.items()}
    return out
def main(root=None,label_path=None,lock_path=None):
    if root is None:root=HERE/"confirmation"
    if label_path is None:label_path=HERE/"groups/prospective-1.csv"
    if lock_path is None:lock_path=HERE/"freeze.json"
    lock=json.loads(lock_path.read_text())
    labels={(r["route"],int(r["frame"])):r for r in csv.DictReader(label_path.open())}
    data=pooled_scores(root,labels)
    combos=sorted({(a,arm,cond) for a,arm,seed,cond in data})
    main=[];gains=[];counts=[];families_table=[]
    for group in GROUPS:
        frame=[v for v in labels.values() if member(v,group)]
        families=sorted({v["family"] for v in frame}); n=len(families)
        counts.append(dict(group=group,frames=len(frame),routes=len({v["route"] for v in frame}),families=n))
        if not n:continue
        boot=np.random.default_rng(126206).integers(n,size=(20000,n))
        means={}
        for a,t,cond in combos:
            values=np.array([[data[a,t,seed,cond][group,f] for f in families] for seed in SEEDS])
            arr=values.mean(0)
            means[a,t,cond]=arr[:,0]
            m=arr.mean(0)
            main.append(dict(group=group,arch=a,arm=t,condition=cond,mse=m[0],psnr=m[1] if len(m)>1 else "",ssim=m[2] if len(m)>1 else ""))
            for k,f in enumerate(families):families_table.append(dict(group=group,arch=a,arm=t,condition=cond,family=f,mse=arr[k,0]))
        def compare(new,old,key):
            x=means[new];y=means[old]
            d=100*(1-x[boot].mean(1)/y[boot].mean(1))
            low,high=np.quantile(d,[.025,.975]) if n>=2 else ("","")
            gains.append(dict(group=group,arch=new[0],arm=new[1],condition=new[2],reference_arch=old[0],reference_arm=old[1],reference_condition=old[2],
                              comparison=key,mse_ref=y.mean(),mse_new=x.mean(),gain=100*(1-x.mean()/y.mean()),low=low,high=high,families=n,frames=len(frame)))
        for a in sorted(set([lock["selected"]["full"],lock["selected"]["balanced"]])):
            for ref,new,key in (("rgb","path","trajectory"),("path","path_commands","commands_after_trajectory"),
                      ("path_commands","full","sensors_after_commands"),("path_sensors","full","commands_after_sensors"),("rgb","full","all_matched")):
                compare((a,new,"native"),(a,ref,"native"),key)
            compare((a,"full","native"),(lock["baseline_rgb"],"rgb","native"),"all_vs_best_rgb")
            if (a,"full_command_path","native") in means:
                compare((a,"full_command_path","native"),(a,"full","native"),"command_path_retrained")
            if "previous_winner" in lock:
                compare((a,"full","native"),(lock["previous_winner"],"full","native"),"full_vs_previous_architecture")
            for (arch,t,cond) in combos:
                if arch==a and t=="full" and cond!="native":
                    compare((a,t,cond),(a,t,"native"),"intervention_vs_native")
    for p,r in (("metrics",main),("gains",gains),("groups",counts),("families",families_table)):write_rows(root/(p+".csv"),r)
if __name__=="__main__":main()
