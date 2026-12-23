"""Small, event-separated weak-supervision experiment preserving 19 semantic classes.

The coarse polygons are assistant annotations, not expert/human ground truth.
This deliberately does not bypass the route-disjoint supervised dataset audit.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys

os.environ.setdefault('USE_TF','0')
os.environ.setdefault('USE_FLAX','0')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from transformers import SegformerForSemanticSegmentation

from tools.turn_scene_experiment import PROJECT,RECORD
from tools.training_device import training_device


def audit(root):
    manifest=root/'annotations.json'
    data=json.loads(manifest.read_text(encoding='utf-8'))
    rows=data['rows'];events={};hashes={};counts={}
    for r in rows:
        split=r['split'];event=r['event_id']
        if split not in ('train','val','test') or r['annotation_status']!='assistant_reviewed_coarse_polygon':
            raise ValueError('Explicit assistant annotation provenance required')
        if events.setdefault(event,split)!=split:raise ValueError('Turn event crosses splits')
        image,mask=root/r['image'],root/r['mask']
        if not image.resolve().is_relative_to(root/split/'images') or not mask.resolve().is_relative_to(root/split/'masks'):
            raise ValueError('Image/mask outside its split')
        im=cv2.imdecode(np.fromfile(str(image),np.uint8),1)
        label=cv2.imdecode(np.fromfile(str(mask),np.uint8),0)
        if im is None or label is None or im.shape[:2]!=label.shape:raise ValueError('Invalid image pair')
        if not set(np.unique(label))<={0,1,255} or not (label==1).any() or not (label==0).any():
            raise ValueError('Invalid/degenerate coarse mask')
        digest=hashlib.sha256(im.tobytes()).hexdigest()
        if hashes.setdefault(digest,split)!=split:raise ValueError('Identical image crosses splits')
        counts[split]=counts.get(split,0)+1
    gaps=[abs(a['time_s']-b['time_s']) for a in rows for b in rows if a['split']!=b['split']]
    if not gaps or min(gaps)<12:raise ValueError('Cross-split temporal buffer is under 12 seconds')
    return {'counts':counts,'events':events,'minimum_cross_split_gap_s':min(gaps),
            'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),
            'same_source_video':True,'route_disjoint':False,'annotation_type':'assistant coarse polygons',
            'accuracy_scope':'proxy score on unambiguous coarse-mask interiors; not expert ground truth'}


class TurnDataset(Dataset):
    def __init__(self,root,split,augment=False):
        self.root,self.augment=root,augment
        self.rows=[r for r in json.loads((root/'annotations.json').read_text(encoding='utf-8'))['rows'] if r['split']==split]
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        r=self.rows[index]
        image=cv2.imdecode(np.fromfile(str(self.root/r['image']),np.uint8),1)[:,:,::-1].copy()
        label=cv2.imdecode(np.fromfile(str(self.root/r['mask']),np.uint8),0)
        if self.augment:
            if random.random()<.5:image=image[:,::-1].copy();label=label[:,::-1].copy()
            image=np.clip(image.astype(float)*random.uniform(.85,1.15),0,255).astype(np.uint8)
        image=cv2.resize(image,(1024,576),interpolation=cv2.INTER_LINEAR)
        label=cv2.resize(label,(1024,576),interpolation=cv2.INTER_NEAREST)
        pixels=(image.astype(np.float32)/255-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
        return torch.from_numpy(pixels.transpose(2,0,1).copy()),torch.from_numpy(label.astype(np.int64))


def binary_logits(logits,road_index=0):
    other=torch.cat((logits[:,:road_index],logits[:,road_index+1:]),dim=1)
    return torch.stack((torch.logsumexp(other,dim=1),logits[:,road_index]),dim=1)


@torch.inference_mode()
def evaluate(model,loader,device):
    model.eval();confusion=np.zeros((2,2),np.int64)
    for pixels,labels in loader:
        logits=binary_logits(model(pixel_values=pixels.to(device)).logits)
        logits=F.interpolate(logits,size=labels.shape[-2:],mode='bilinear',align_corners=False)
        pred=logits.argmax(1).cpu();valid=labels!=255
        confusion+=torch.bincount(labels[valid]*2+pred[valid],minlength=4).reshape(2,2).numpy()
    tn,fp,fn,tp=map(int,confusion.ravel())
    return {'road_iou':tp/max(tp+fp+fn,1),'road_precision':tp/max(tp+fp,1),'road_recall':tp/max(tp+fn,1),'confusion':confusion.tolist()}


def train(args):
    root=args.dataset.resolve();check=audit(root)
    device = training_device(getattr(args, "device", "auto"), getattr(args, "npu_index", 0))
    random.seed(17);np.random.seed(17);torch.manual_seed(17)
    torch.set_num_threads(4);cv2.setNumThreads(2)
    base=PROJECT/'models/segformer-b0-finetuned-cityscapes-1024-1024'
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    model=SegformerForSemanticSegmentation.from_pretrained(str(base)).to(device)
    teacher=copy.deepcopy(model).eval()
    for p in teacher.parameters():p.requires_grad_(False)
    for name,p in model.named_parameters():
        p.requires_grad_(name.startswith('decode_head.') or name.startswith('segformer.encoder.block.3.'))
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-5,weight_decay=.01)
    train_loader=DataLoader(TurnDataset(root,'train',True),batch_size=2,shuffle=True,num_workers=0)
    val_loader=DataLoader(TurnDataset(root,'val'),batch_size=2,shuffle=False,num_workers=0)
    test_loader=DataLoader(TurnDataset(root,'test'),batch_size=2,shuffle=False,num_workers=0)
    baseline=evaluate(model,val_loader,device);best_iou=baseline['road_iou'];best_epoch=0
    model.save_pretrained(out)
    history=[]
    print(json.dumps({'baseline_val':baseline,'audit':check}),flush=True)
    for epoch in range(1,args.epochs+1):
        model.train();losses=[]
        # Frozen encoder layers keep their pretrained statistics; decoder trains.
        model.segformer.encoder.eval()
        for pixels,labels in train_loader:
            pixels,labels=pixels.to(device),labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():reference=teacher(pixel_values=pixels).logits
            logits=model(pixel_values=pixels).logits
            binary=F.interpolate(binary_logits(logits),size=labels.shape[-2:],mode='bilinear',align_corners=False)
            supervised=F.cross_entropy(binary,labels,ignore_index=255)
            # Retain non-road semantic information used by person/pole review.
            kd=F.kl_div(F.log_softmax(logits,1),F.softmax(reference,1),reduction='none').sum(1).mean()
            loss=supervised+.25*kd
            if not torch.isfinite(loss):raise ValueError('Non-finite training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step();losses.append(float(loss.detach()))
        metrics=evaluate(model,val_loader,device)
        row={'epoch':epoch,'train_loss':float(np.mean(losses)),**metrics};history.append(row)
        print(json.dumps(row),flush=True)
        if metrics['road_iou']>best_iou:
            best_iou,best_epoch=metrics['road_iou'],epoch;model.save_pretrained(out)
        (out/'training_progress.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
    del model
    chosen=SegformerForSemanticSegmentation.from_pretrained(str(out)).to(device).eval()
    report={'audit':check,'seed':17,'epochs':args.epochs,'optimizer':'AdamW lr=1e-5 wd=.01',
            'base_model':str(base),'model':str(out),'preserved_semantic_classes':19,
            'trainable':'last encoder stage + decoder; earlier encoder frozen',
            'loss':'binary road CE ignoring 255 + .25 teacher KL over original 19 classes',
            'baseline_val':baseline,'chosen_epoch':best_epoch,'chosen_val':evaluate(chosen,val_loader,device),
            'baseline_test':evaluate(teacher,test_loader,device),'chosen_test':evaluate(chosen,test_loader,device),
            'history':history,'human_ground_truth':False,'route_disjoint':False}
    (out/'training_metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='history'},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--dataset',type=Path,default=RECORD/'dataset')
    p.add_argument('--output',type=Path,default=PROJECT/'models/segformer-b0-turn-scenes-20261108')
    p.add_argument("--device", choices=("auto", "cuda", "cpu", "npu"), default="auto")
    p.add_argument("--npu-index", type=int, default=0)
    train(p.parse_args())
