import argparse,json,sys
from pathlib import Path
from common import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--scope',choices=['smoke','full'],required=True);p.add_argument('--model',choices=['all',*MODELS],default='all');a=p.parse_args()
    from PIL import Image
    recs,images=select(a.scope);models=MODELS if a.model=='all' else [a.model];errors=[];records=[]
    for model in models:
        try:cp,h=checkpoint(a.data,model);records.append({'checkpoint':str(cp),'sha256':h})
        except Exception as e:errors.append(str(e))
        if model in ('mstcn','actionformer'):
            for r in recs:
                try:feature(a.data,model,r,False)
                except Exception as e:errors.append(str(e))
    if any(m not in ('mstcn','actionformer') for m in models):
        for i in images:
            try:
                with Image.open(a.data/'object_detection_images'/i['file_name']) as im:
                    if list(im.size)!=i['image_size']:raise ValueError('image dimensions mismatch')
                    im.verify()
            except Exception as e:errors.append(f"{i['file_name']}: {e}")
    print(json.dumps({'scope':a.scope,'recordings':len(recs),'images':len(images),'checkpoints':records,'errors':errors},indent=2))
    if errors:sys.exit(2)
if __name__=='__main__':main()
