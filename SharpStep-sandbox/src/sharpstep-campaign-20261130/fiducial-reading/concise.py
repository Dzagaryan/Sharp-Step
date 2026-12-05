from paths import H,read
r=read(H/'results.json');f=read(H/'frozen.json')
for m in ['raw/stock/0','raw/strict/0','raw/tight/0',*f['chosen'].values()]:
 a=r['methods'][m];o=a['overall'];b=a['totals'];print(m,round(a['primary']*100,2),b[1],b[0],*(round(o[k],3) if o[k]!=None else None for k in ['correct_id','corner_error','false_frames','negative_false','cold','ever','first_read_ms']),b[5:11],[round(a['lights'][l]['useful']*100,2) for l in a['lights']])
print('REGISTER',r['registered_pair'],'ADAPT',r['strict_controls'],'MATCHED',r['matched'])
for n in [f['classical'],f['network']]:
 print(n,r['methods'][n]['by_size_contrast'])
for name in ['dev','fresh']:
 print(name)
 for m,a in read(H/(name+'-paced.json'))['methods'].items():print(m,a['timely'],a['received'],a['replaced'],a['raw_to_result_ms'],a['timely_scores']['useful'],a['detector_ms'],a['restore_ms'])
print('MANIFEST',[(k,v) for k,v in read(H/'manifest-audit.json').items() if k!='observed'])
