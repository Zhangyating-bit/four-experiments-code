"""Generate exactly one final submission in template order from the frozen config."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd,joblib
from scipy.special import softmax

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=Path('data'));p.add_argument('--cache',type=Path,default=Path('cache'));p.add_argument('--results',type=Path,default=Path('results'));p.add_argument('--out',type=Path,default=Path('submission.csv'));a=p.parse_args()
 cfg=json.loads((a.results/'selected_config.json').read_text());z=np.load(a.cache/'test_features.npz',allow_pickle=True);sample=pd.read_csv(a.data/'sample_submission.csv');assert np.array_equal(sample.image_id,z['image_ids'])
 X=z[cfg['features']];prior=softmax(50*X@z['text'].T,axis=1)
 if cfg['alpha']==1:prob=prior
 else:
  model=joblib.load(a.results/'classifier.joblib');prob=(1-cfg['alpha'])*model.predict_proba(X)+cfg['alpha']*prior
 sample['label']=prob.argmax(1).astype(int)
 assert list(sample.columns)==['image_id','label'];assert len(sample)==378;assert sample.image_id.is_unique;assert sample.label.between(0,9).all();assert not sample.isna().any().any()
 assert set(sample.image_id)=={p.stem for p in (a.data/'test').glob('*.png')}
 sample.to_csv(a.out,index=False,encoding='utf-8');np.savez_compressed(a.results/'test_probabilities.npz',probabilities=prob,image_ids=sample.image_id.to_numpy())
 confidence=np.sort(prob,axis=1);audit={'rows':len(sample),'columns':list(sample.columns),'id_order_matches_template':True,'labels_are_integers_0_9':True,'prediction_counts':{str(k):int(v) for k,v in sample.label.value_counts().sort_index().items()},'sha256':hashlib.sha256(a.out.read_bytes()).hexdigest(),'official_submissions_performed':0,'test_score':None,'config':cfg}
 (a.results/'submission_audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2))
 pd.DataFrame({'image_id':sample.image_id,'predicted_label':sample.label,'max_probability':prob.max(1),'top2_margin':confidence[:,-1]-confidence[:,-2]}).to_csv(a.results/'prediction_confidence.csv',index=False)
if __name__=='__main__':main()
