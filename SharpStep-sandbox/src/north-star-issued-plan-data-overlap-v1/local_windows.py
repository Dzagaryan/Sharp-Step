from pathlib import Path
import json
H=Path(__file__).resolve().parent;R=H.parent
read=lambda p:json.loads(p.read_text())
rows=[]
for case,b in read(H/'eligibility.json').items():
    state=read(R/'north-star-requested-exposure-dev-v1/scores'/(case+'.json'))
    for x in b['rows']:
        if not (x['lead'] and x['full20_action_changes'] and x['high'] and x['near']>0):continue
        w=state['windows'][x['w0']//12];assert w['first']==x['w0']
        fs=state['frames'][w['first']:w['first']+12]
        fraction=[f['frame'] for f in fs if f['ms']['H']!=f['ms']['HP']]
        methods={}
        for operator in ['raw','wiener','sensor_post']:
            a,b=[w['methods'][k+'/'+operator] for k in ['H','HP']]
            methods[operator]=dict(H=a,HP=b,epe_gain=a['epe']-b['epe'],retention_gain=b['retention']-a['retention'],
                                   full_db_gain=b['full_db']-a['full_db'],crop_db_gain=b['crop_db']-a['crop_db'])
        rows.append(dict(case=case,event_frame=x['frame'],window=w['first'],support=w['eligible'],changed_frames_in_window=fraction,methods=methods))
(H/'local-windows.json').write_text(json.dumps(rows,indent=2)+'\n')
for row in rows:
 k=row['methods']['sensor_post'];print(row['case'],row['event_frame'],row['window'],row['support'],row['changed_frames_in_window'],k['H']['epe'],k['HP']['epe'],k['epe_gain'],k['retention_gain'],k['full_db_gain'],k['crop_db_gain'])
