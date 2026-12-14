"""Pinned Qwen/PEFT model construction; imports GPU libraries only when called."""
import re, random, importlib.metadata as md
import numpy as np
from execution_data import require
MODEL='Qwen/Qwen3-VL-4B-Instruct'
PROJECTIONS=('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')
DECODER=re.compile(r'^model\.language_model\.layers\.\d+\.(?:self_attn|mlp)\.(?:'+'|'.join(PROJECTIONS)+r')$')

def seed_all(seed):
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def environment():
    import torch
    return {'versions':{k:md.version(k) for k in ('torch','torchvision','transformers','peft','bitsandbytes','accelerate')},'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'vram_bytes':torch.cuda.get_device_properties(0).total_memory}

def load_model(revision,attention='sdpa',local=False,training=False,adapter=None,config=None):
    import torch, transformers, bitsandbytes as bnb, peft
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, BitsAndBytesConfig
    require(transformers.__version__=='4.57.3' and peft.__version__=='0.18.0','pinned library versions required')
    require(re.fullmatch(r'[0-9a-f]{40}',revision) is not None,'immutable 40-hex model commit required')
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'single BF16-capable CUDA GPU required')
    # Skip all visual modules and output head; assert actual quantized module set below.
    q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=['model.visual','visual','lm_head'])
    proc=AutoProcessor.from_pretrained(MODEL,revision=revision,local_files_only=local,trust_remote_code=False)
    base=Qwen3VLForConditionalGeneration.from_pretrained(MODEL,revision=revision,local_files_only=local,torch_dtype=torch.bfloat16,quantization_config=q,device_map={'':0},attn_implementation=attention,trust_remote_code=False)
    require(base.config.text_config.num_hidden_layers==36,'unexpected model architecture')
    targets=[n for n,m in base.named_modules() if DECODER.fullmatch(n)]
    require(len(targets)==36*7,'expected 252 decoder projections')
    quant=[n for n,m in base.named_modules() if isinstance(m,bnb.nn.Linear4bit)]
    require(set(quant)==set(targets),f'unexpected quantized module set: missing={set(targets)-set(quant)} extra={set(quant)-set(targets)}')
    require(all(p.dtype==torch.bfloat16 for p in base.visual.parameters() if p.is_floating_point()),'vision encoder/merger precision differs')
    for p in base.parameters():p.requires_grad_(False)
    # Do not call prepare_model_for_kbit_training: it can cast all non-quantized parameters, including vision, to FP32.
    if training:
        require(config is not None,'training config required')
        base.config.use_cache=False
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        if adapter: model=peft.PeftModel.from_pretrained(base,adapter,is_trainable=True,autocast_adapter_dtype=True)
        else:
            model=peft.get_peft_model(base,peft.LoraConfig(r=config['rank'],lora_alpha=config['alpha'],lora_dropout=config['lora_dropout'],target_modules=targets,bias='none',task_type='CAUSAL_LM'),autocast_adapter_dtype=True)
        trainable=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
        require(len(trainable)==2*len(targets),'incorrect adapter parameter count')
        require(all('model.language_model.layers.' in n and ('lora_A.' in n or 'lora_B.' in n) and p.dtype==torch.float32 for n,p in trainable),'unexpected trainable module or dtype')
        model.train();base.visual.eval()
    elif adapter:model=peft.PeftModel.from_pretrained(base,adapter,is_trainable=False,autocast_adapter_dtype=True);model.eval()
    else:model=base;model.eval()
    audit={'model':MODEL,'revision':revision,'quantized_modules':quant,'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'trainable_names':[n for n,p in model.named_parameters() if p.requires_grad],'environment':environment(),'attention':attention}
    return model,proc,audit

def to_cuda(batch):
    import torch
    return {k:v.to('cuda:0',dtype=torch.bfloat16 if k.startswith('pixel_values') else v.dtype) for k,v in batch.items()}

def assistant_ce(model,batch):
    """Exact causal shift, summed CE over unmasked labels, no logits for prefix/pad.
    Uses v4.57.3 Qwen logits_to_keep tensor index API, verified in upstream source.
    """
    import torch
    import torch.nn.functional as F
    labels=batch['labels'];require(labels.shape==batch['input_ids'].shape and labels.shape[0]==1 and labels[0,0]==-100,'invalid assistant mask')
    pos=torch.where(labels[0,1:]!=-100)[0];require(pos.numel()>0,'no supervised tokens')
    y=labels[0,pos+1]
    kwargs={k:v for k,v in batch.items() if k!='labels'}
    with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=labels.is_cuda):
        out=model(**kwargs,logits_to_keep=pos,use_cache=False)
    require(out.logits.shape[:2]==(1,pos.numel()),'selective logits API mismatch')
    return F.cross_entropy(out.logits[0].float(),y,reduction='sum'),int(pos.numel())

def normalize_grads(params,token_count):
    require(token_count>0,'empty gradient accumulation')
    for p in params:
        if p.grad is not None:p.grad.div_(token_count)
