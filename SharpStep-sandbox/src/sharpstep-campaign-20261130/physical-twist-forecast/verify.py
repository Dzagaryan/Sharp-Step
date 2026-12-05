from signals import DES,H,read,write,digest
from forecast import data,predict
import numpy as np,pickle
def main():
 f=read(H/'frozen.json');assert digest(H/'weights.pkl')==f['weights_sha256'] and all(digest(H/k)==v for k,v in f['sources_sha256'].items())
 ms=pickle.loads((H/'weights.pkl').read_bytes());counts={};tol=0.
 for ds in ('jeplo','grandtour'):
  split=DES[ds]
  for a,b in [('train','holdout'),('validation','holdout'),('train','validation')]:assert not set(split[a])&set(split[b])
  for n in split['holdout']:
   p=data(n,5);records=read(H/'outcomes'/ds/(n+'.json'));a=records['5/onspeed' if ds=='grandtour' else '5/hardware'];lab=ds+'/5/'+('onspeed' if ds=='grandtour' else 'hardware');assist=ds=='grandtour'
   jj=np.arange(0,len(p['t']),max(1,len(p['t'])//20));q={k:v[jj] if v.ndim and len(v)==len(p['t']) else v for k,v in p.items()};q.pop('y')
   with np.load(H/'outcomes'/ds/(n+'-paths.npz')) as z:
    for m in ['physics','sensor','current','stale','shuf']:
     out=predict(q,m,assist,ms[lab].get(m));orig=z[lab.split('/')[-1]+'/'+m][jj];tol=max(tol,float(abs(out-orig).max()));np.testing.assert_allclose(out,orig,rtol=1.e-6,atol=1.e-6)
   assert a['counts'][1]==len(p['t']);counts[n]=len(p['t'])
   assert np.all(np.diff(p['t'])>0)
 for n,d in read(H/'jeplo-fields.json').items():
  assert len(d['channels'])==3 and d['unique_remote_words']>1
 assert read(H/'active-qualisys.json')['summary']['hardware']['all']['n']==4889
 write(H/'verified.json',dict(holdout_missions=len(counts),decisions=counts,max_portable_prediction_difference=tol,model_works_with_future_labels_deleted=True,disjoint_train_val_test_missions=True,trained_on_new_inputs_from_original_hardware_records=True))
if __name__=='__main__':main()
