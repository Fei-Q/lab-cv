"""Prepared inputs and timestamped multi-image Qwen encoding. No label leakage into prefix."""
import hashlib, json, math, os
from pathlib import Path
from prompts import render

def require(ok,msg):
    if not ok: raise ValueError(msg)
def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
def compact(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def atomic(path,x):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n');os.replace(tmp,path)
def append(path,x):
    with open(path,'a') as f:f.write(compact(x)+'\n')

def load_dataset(root):
    summary=json.loads((root/'summary.json').read_text());require(summary['status']=='frames_materialized','Run prepare.sh frames first')
    data={};hashes={};people={}
    for split,n in [('train',150),('valid',15)]:
        folder=root/split
        for name in ('inputs.jsonl','targets.jsonl','prompts.jsonl'):hashes[f'{split}/{name}']=sha(folder/name)
        ins,tgs,prs=(rows(folder/k) for k in ('inputs.jsonl','targets.jsonl','prompts.jsonl'))
        require(len(ins)==len(tgs)==len(prs)==n,f'Expected {n} {split} examples')
        data[split]=[];people[split]=set();seen=set();receipts={}
        for x,y,p in zip(ins,tgs,prs):
            i=x['example_id'];require(i==y['example_id']==p['example_id'] and i not in seen and x['split']==split,'ID/split mismatch');seen.add(i);people[split].add(x['video_id'].split('_')[0]);require(render(x)=={k:p[k] for k in ('system','user_text')},f'Prompt differs {i}')
            require(x['frames'] and len(x['frames'])<=32 and y['target']['steps'],f'Empty input or target {i}')
            path=root/'frames'/split/x['video_id']/'receipt.json'
            if path not in receipts:
                receipts[path]=json.loads(path.read_text());hashes[str(path.relative_to(root))]=sha(path)
            receipt=receipts[path];last=-1
            for f in x['frames']:
                q=root/f['path'];k=f['source_frame_index'];require(q.resolve().is_relative_to(root.resolve()) and q.parent==path.parent and q.name==f'{k:07d}.png' and q.is_file() and k>last,f'Bad/missing frame {i} {q}');last=k
                require(abs(receipt['frames'][str(k)]['actual_time_s']-f['time_s'])<1e-5,f'Frame time mismatch {i}')
            data[split].append({'id':i,'input':x,'target':y['target'],'prompt':{k:p[k] for k in ('system','user_text')},'difficulty':y.get('selection_difficulty',0)})
    require(not people['train']&people['valid'],'Participant overlap');hashes['source_manifest.json']=sha(root/'source_manifest.json');hashes['summary.json']=sha(root/'summary.json')
    return data,hashes

class Encoder:
    def __init__(self,proc,root,cache,cap=1024,max_tokens=65536):
        self.proc=proc;self.root=root;self.cache=cache;self.cap=cap;self.max_tokens=max_tokens;self.eos=proc.tokenizer.convert_tokens_to_ids('<|im_end|>')
    def prefix(self,row):
        import torch
        from PIL import Image
        x=row['input'];frames=x['frames'];p=self.proc
        # Each image has an adjacent explicit recording-relative time label. No fake uniform video FPS.
        content=[{'type':'text','text':row['prompt']['user_text']}]
        for f in frames:
            content += [{'type':'text','text':f"\nFrame {f['id']} at {f['time_s']:.6f} recording seconds:"},{'type':'image'}]
        messages=[{'role':'system','content':[{'type':'text','text':row['prompt']['system']}]},{'role':'user','content':content}]
        text=p.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        key=hashlib.sha256((text+compact([sha(self.root/f['path']) for f in frames])).encode()).hexdigest()
        dest=self.cache/(key+'.pt') if self.cache else None
        if dest and dest.exists():z=torch.load(dest,map_location='cpu',weights_only=True)
        else:
            imgs=[]
            for f in frames:
                with Image.open(self.root/f['path']) as im:imgs.append(im.convert('RGB'))
            require(all(im.size==(768,576) for im in imgs),'Unexpected frame size')
            require(text.count(p.image_token)==len(imgs),'Image placeholder count mismatch')
            z=dict(p(text=[text],images=imgs,images_kwargs={'do_resize':False},return_tensors='pt',padding=False,truncation=False))
            require(set(z)=={'input_ids','attention_mask','pixel_values','image_grid_thw'},f'Unexpected processor keys {set(z)}')
            require(z['image_grid_thw'].tolist()==[[1,36,48]]*len(imgs),'Processor changed visual grid')
            require(int((z['input_ids']==p.image_token_id).sum())==432*len(imgs),'Image token count mismatch')
            # Match the existing runner's BF16 transfer, reducing disk cache size.
            z['pixel_values']=z['pixel_values'].to(torch.bfloat16)
            if dest:
                dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix('.tmp');torch.save(z,tmp);os.replace(tmp,dest)
        require(z['input_ids'].shape[1]+self.cap<=self.max_tokens,'Context budget exceeded; refusing truncation')
        return z,messages,text
    def encode(self,row,training):
        import torch
        z,msg,text=self.prefix(row);z=dict(z)
        if training:
            ans=compact(row['target']);p=self.proc;full=p.apply_chat_template(msg+[{'role':'assistant','content':[{'type':'text','text':ans}]}],tokenize=False,add_generation_prompt=False)
            require(full.startswith(text+ans) and full[len(text)+len(ans):].strip()=='<|im_end|>','Assistant boundary mismatch')
            ids=p.tokenizer.encode(ans,add_special_tokens=False);require(len(ids)+1<=self.cap and not set(ids)&set(p.tokenizer.all_special_ids),'Target exceeds cap or contains special tokens')
            require(p.tokenizer.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)==ans,'Target token round trip mismatch')
            tail=torch.tensor([ids+[self.eos]],dtype=z['input_ids'].dtype);n=z['input_ids'].shape[1];z['input_ids']=torch.cat([z['input_ids'],tail],1);z['labels']=z['input_ids'].clone();z['labels'][:,:n]=-100;z['attention_mask']=torch.ones_like(z['input_ids'])
        return z
