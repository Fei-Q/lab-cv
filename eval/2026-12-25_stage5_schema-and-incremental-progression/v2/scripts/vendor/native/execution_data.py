"""Phase IV dataset loader and archived Phase III timestamped-image Qwen encoder."""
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
    """Phase IV loader. Virtual edited media timestamps validated separately from source PTS."""
    from prepare import validate
    root=Path(root)
    summary=json.loads((root/'summary.json').read_text())
    require(summary['status']=='frames_materialized','Run Phase IV prepare.py all/frames first')
    validate(root,media=True)
    data={};hashes={}; provenance={x['example_id']:x for x in rows(root/'provenance.jsonl')}
    for split in ('train','valid'):
        folder=root/split
        ins,tgs,prs=(rows(folder/k) for k in ('inputs.jsonl','targets.jsonl','prompts.jsonl'))
        require(len(ins)==summary['counts'][split]['variants'],'Summary count mismatch')
        for name in ('inputs.jsonl','targets.jsonl','prompts.jsonl'):hashes[f'{split}/{name}']=sha(folder/name)
        data[split]=[{'id':x['example_id'],'input':x,'target':y['target'],'prompt':{k:p[k] for k in ('system','user_text')},'difficulty':y.get('selection_difficulty',0),'provenance':provenance[x['example_id']]} for x,y,p in zip(ins,tgs,prs)]
        for x in ins:
            path=root/x['frames'][0]['path'];receipt=path.parent/'receipt.json';rel=str(receipt.relative_to(root))
            if rel not in hashes:hashes[rel]=sha(receipt)
    for name in ('source_inventory.json','summary.json','config.json','edit_manifests.jsonl','base_windows.jsonl','provenance.jsonl'):hashes[name]=sha(root/name)
    return data,hashes

class Encoder:
    def __init__(self,proc,root,cache,cap=1024,max_tokens=65536,text_only=False):
        self.text_only=text_only;self.proc=proc;self.root=root;self.cache=cache;self.cap=cap;self.max_tokens=max_tokens;self.eos=proc.tokenizer.convert_tokens_to_ids('<|im_end|>')
    def prefix(self,row):
        import torch
        from PIL import Image
        x=row['input'];frames=x['frames'];p=self.proc
        # Each image has an adjacent explicit recording-relative time label. No fake uniform video FPS.
        content=[{'type':'text','text':row['prompt']['user_text']}]
        for f in ([] if self.text_only else frames):
            content += [{'type':'text','text':f"\nFrame {f['id']} at {f['time_s']:.6f} recording seconds:"},{'type':'image'}]
        messages=[{'role':'system','content':[{'type':'text','text':row['prompt']['system']}]},{'role':'user','content':content}]
        text=p.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        if self.text_only:
            z=dict(p.tokenizer(text,return_tensors='pt',add_special_tokens=False));require(z['input_ids'].shape[1]+self.cap<=self.max_tokens,'Context budget exceeded');return z,messages,text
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
