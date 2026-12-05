from budget import *
comparison={}
for label,folder in [('development',src),('prospective',H/'cases')]:
    cases=sorted(folder.glob('*-B-rows'))
    for case in cases:
        z=collect_marks(case);e=z['ep'];fr=z['fs'][6:66]
        ms95=lambda expr:p95(np.asarray(expr)*1000)
        queue=[v['begin']-v['kick'] for f in fr for v in z['tiles'][str(f['frame'])]]
        vals=dict(tile_service95=ms95([max(v['adc']-v['begin'] for v in z['tiles'][str(f['frame'])]) for f in fr]),raw_tail95=ms95([f['raw_host']-e-f['last_row_end_s'] for f in fr]),post95=ms95([f['ready_host']-f['raw_host'] for f in fr]),physics_debt95=ms95(z['h']-z['phy']),tile_queue95=ms95(queue))
        comparison[label+'/'+case.name]=vals
        print(case.name,*[round(v,1) for v in vals.values()])
save('comparison-workload.json',comparison)
