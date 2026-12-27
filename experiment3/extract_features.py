"""Frozen public CLIP features. Never trains on test images or uses test labels."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
import clip

MODEL_SHA256='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
CLASSES=['airplane','car','bird','cat','deer','dog','frog','horse','ship','truck']
TEMPLATES=['a photo of a {}.','a blurry photo of a {}.','a low resolution photo of a {}.','a small photo of a {}.','a photo of the {}.','a cropped photo of a {}.']

def main():
 p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True);p.add_argument('--split',choices=['train','test'],default='train');p.add_argument('--data',type=Path,default=Path('data'));p.add_argument('--cache',type=Path,default=Path('cache'));p.add_argument('--batch-size',type=int,default=32);a=p.parse_args()
 a.cache.mkdir(parents=True,exist_ok=True)
 assert hashlib.sha256(a.weights.read_bytes()).hexdigest()==MODEL_SHA256,'Checkpoint hash mismatch'
 device='mps' if torch.backends.mps.is_available() else 'cpu'
 torch.set_num_threads(4); torch.manual_seed(202610411)
 model,preprocess=clip.load(str(a.weights),device='cpu',jit=False)
 model=model.float().eval().to(device)
 for param in model.parameters():param.requires_grad_(False)
 print('device',device,'split',a.split,flush=True)
 rows=pd.read_csv(a.data/('train.csv' if a.split=='train' else 'sample_submission.csv'))
 feats=[];flips=[];start=time.time()
 with torch.inference_mode():
  for offset in range(0,len(rows),a.batch_size):
   images=[Image.open(a.data/a.split/(x+'.png')).convert('RGB') for x in rows.image_id.iloc[offset:offset+a.batch_size]]
   x=torch.stack([preprocess(im) for im in images]+[preprocess(ImageOps.mirror(im)) for im in images]).to(device)
   z=model.encode_image(x).float();z=z/z.norm(dim=-1,keepdim=True);z=z.cpu().numpy()
   feats.append(z[:len(images)]);flips.append(z[len(images):]);print(offset+len(images),len(rows),'seconds',round(time.time()-start,1),flush=True)
  text=[]
  for name in CLASSES:
   tokens=clip.tokenize([t.format(name) for t in TEMPLATES]).to(device)
   z=model.encode_text(tokens).float();z=z/z.norm(dim=-1,keepdim=True);z=z.mean(0);z=z/z.norm();text.append(z.cpu().numpy())
  text=np.stack(text)
 f=np.concatenate(feats);ff=np.concatenate(flips);tta=(f+ff)/2;tta/=np.linalg.norm(tta,axis=1,keepdims=True)
 np.savez_compressed(a.cache/(a.split+'_features.npz'),image_ids=rows.image_id.to_numpy(),single=f,tta=tta,text=text)
 (a.cache/'feature_metadata.json').write_text(json.dumps({'backbone':'OpenAI CLIP ViT-B/32','checkpoint_sha256':MODEL_SHA256,'device':device,'torch':torch.__version__,'templates':TEMPLATES,'text_classes':CLASSES,'input_size':224,'preprocess':'official CLIP resize bicubic, center crop, RGB, normalize','tta':'L2 normalize mean of original and horizontal flip unit features','feature_dim':512},indent=2))
 print('saved',a.cache/(a.split+'_features.npz'),flush=True)
if __name__=='__main__':main()
