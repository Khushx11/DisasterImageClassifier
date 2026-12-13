"""Generate an independent small CrisisMMD deployment. No post content is shipped."""
import argparse, csv, hashlib, json, random, re
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image, ImageOps
from src.models import Fusion
import onnxruntime as ort

torch.set_num_threads(2)
torch.manual_seed(73)
args=argparse.ArgumentParser()
args.add_argument('raw',type=Path)
args.add_argument('--check',action='store_true')
raw=(params:=args.parse_args()).raw
out=Path('public/model')
weights=raw/'weights.pth'
assert hashlib.sha256(weights.read_bytes()).hexdigest()=='f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
vision=resnet18()
vision.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'))
vision.fc=nn.Identity()
vision.eval()
transform=ResNet18_Weights.IMAGENET1K_V1.transforms()
labels={}
for path in sorted((raw/'files_individual_events').glob('*.tsv')):
    labels.update({row['image_path']:row['image_info'] for row in csv.DictReader(path.open(),delimiter='\t')})

def caption(text):
    counts=torch.zeros(1024)
    for word in re.findall('[a-z0-9]{2,}',re.sub(r'https?://\S+|@\w+', ' ',text.lower())):
        pos=0
        for ch in word:
            pos=(pos*31+ord(ch))%1024
        counts[pos]+=1
    return nn.functional.normalize(counts,dim=0)

seen=set()
def subset(split,n):
    doc=json.loads((raw/(split+'.json')).read_text())
    selected=random.Random(73).sample(doc if isinstance(doc,list) else doc['data'],n)
    images=[]; texts=[]; target=[]
    for r in selected:
        file=raw/r['image_path']
        if not file.exists() and params.check: continue
        with Image.open(file) as im:
            pic=ImageOps.exif_transpose(im).convert('RGB')
            keys={('image',hashlib.sha256(pic.tobytes()).digest()),('tweet',str(r['tweet_id']))}
            if seen & keys:continue
            seen.update(keys)
            images.append(transform(pic))
        texts.append(caption(r['tweet_text']))
        target.append(int(labels[r['image_path']]=='informative'))
    image=torch.stack(images)
    with torch.no_grad():
        vectors=torch.cat([vision(batch) for batch in image.split(12)])
    return image,torch.stack(texts),vectors,torch.tensor(target)

_,text,x,y=subset('train',200)
print('Training',len(y),y.sum().item(),flush=True)
if params.check:
    example,tc,xc,yc=sample=(torch.zeros(1,3,224,224),text[:1],x[:1],y[:1])
else:
    example,tc,xc,yc=subset('test',60)

class Compare(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision=vision
        self.models=nn.ModuleList()
        for kind in ('gated','image','text'):
            model=Fusion(kind,text_dim=1024,hidden=48,dropout=.35)
            opt=torch.optim.AdamW(model.parameters(),lr=.002)
            loss=nn.CrossEntropyLoss(weight=len(y)/(2*torch.bincount(y).float()))
            for epoch in range(26):
                for idx in torch.randperm(len(y)).split(32):
                    availability=torch.ones(len(idx),2)
                    if kind=='gated':availability[:,0]=(torch.rand(len(idx))>.3).float()
                    pred,aux,_=model(text[idx],x[idx],availability)
                    objective=loss(pred,y[idx])
                    if aux is not None: objective=objective+.1*loss(aux[1],y[idx])
                    opt.zero_grad();objective.backward();opt.step()
            self.models.append(model.eval())

    def forward(self,image,words,mask):
        features=self.vision(image)
        g,i,t=[torch.softmax(m(words,features,mask)[0],dim=1)[:,1] for m in self.models]
        return torch.stack((g,i+(t-i)*.5*mask[:,0],i),1)

model=Compare().eval()
inputs=(example[:1],tc[:1],torch.ones(1,2))
dest=(raw/'check.onnx') if params.check else out/'compare.onnx'
torch.onnx.export(model,inputs,str(dest),opset_version=17,dynamo=False,input_names=['image','words','mask'],output_names=['scores'])
session=ort.InferenceSession(str(dest),providers=['CPUExecutionProvider'])
with torch.no_grad():
    for mask in [torch.ones(1,2),torch.tensor([[0.,1.]])]:
        tensor=(inputs[0],inputs[1]*mask[0,0],mask)
        scores=session.run(None,{k:v.numpy() for k,v in zip(['image','words','mask'],tensor)})[0]
        np.testing.assert_allclose(scores,model(*tensor).numpy(),atol=1e-5)
        if mask[0,0]==0:assert scores[0,1]==scores[0,2]
if not params.check:
    from sklearn.metrics import f1_score
    with torch.no_grad():
        mask=torch.stack(((tc.sum(1)>0).float(),torch.ones(len(tc))),1)
        predicted=model(example,tc,mask).numpy()
    metrics={'training':len(y),'test':len(yc),'test_positive':int(yc.sum()),'macro_f1':{k:f1_score(yc.numpy(),p>.5,average='macro') for k,p in zip(['gated','late','image'],predicted.T)},'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}
    (out/'validation.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print(metrics)
print('PyTorch and ONNX parity OK')
