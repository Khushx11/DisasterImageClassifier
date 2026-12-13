"""Prepare the smaller hosted-model input in a separate directory."""
from pathlib import Path
import json
import random
import sys
import requests

base='https://huggingface.co/datasets/QCRI/CrisisMMD/resolve/10a5626ba112ab9c50369c473a2062bcf205d708/'
root=Path(sys.argv[1]).resolve()
def fetch(path, url=None):
    file=(root/path).resolve()
    if not file.is_relative_to(root):
        raise ValueError('Unexpected dataset path')
    file.parent.mkdir(parents=True,exist_ok=True)
    if not file.exists():
        response=requests.get(url or base+path,timeout=120)
        response.raise_for_status()
        file.write_bytes(response.content)
    return file

fetch('weights.pth','https://download.pytorch.org/models/resnet18-f37072fd.pth')
for split,count in [('train',200),('test',60)]:
    source=fetch(split+'.json',base+'informative/'+split+'.json')
    data=json.loads(source.read_text())
    records=data if isinstance(data,list) else data['data']
    for row in random.Random(73).sample(records,count):
        fetch('files_individual_events/'+row['event_name']+'_final_data.tsv')
        fetch(row['image_path'])
