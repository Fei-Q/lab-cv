"""Serialize the original JSON answer and describe direct-loss masking.
Offsets are Python Unicode character offsets, half-open, relative to answer_text.
The runner must align them against the actual full chat template/token offsets.
These are not token indices. Do not give this metadata to the model.
"""
import hashlib,json

def dump(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)

def serialize_target(row):
    t=row['target'];cs=t['corrections'];m=row['correction_supervision_mask'];assert len(cs)==len(m) and all(type(x)==bool for x in m)
    text='{"corrections":[';spans=[];delims=[]
    start_list=len(text)-1
    for j,c in enumerate(cs):
        if j:delims.append((len(text),len(text)+1));text+=','
        a=len(text);text+=dump(c);spans.append([a,len(text)])
    close_list=len(text);text+='],"steps":';step_start=len(text);text+=dump(t['steps'])+'}'
    assert text==dump(t)
    if cs and not any(m):mask=[[1,close_list+2]] # entire corrections key and list, incl following comma
    else:
        mask=[s for s,enabled in zip(spans,m) if not enabled]
        # In mixed cases avoid learning separators and list termination as an
        # exhaustive judgment about uncertain entries. Retain supported objects.
        if cs and not all(m):
            mask.extend([list(s) for j,s in enumerate(delims) if not(m[j] and m[j+1])]);mask.append([close_list,close_list+1])
    merged=[]
    for a,b in sorted(mask):
        if merged and a<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],b)
        else:merged.append([a,b])
    assert all(0<=a<b<=step_start for a,b in merged)
    return {'answer_text':text,'answer_sha256':hashlib.sha256(text.encode()).hexdigest(),'correction_entry_spans':spans,'masked_char_spans':merged,'steps_span':[step_start,len(text)-1],'mode':'full' if all(m) else 'partial_corrections' if any(m) else 'steps_direct_loss_only'}

def mask_overlapping_offsets(offsets,answer_start,spans):
    """True = suppress direct next-token loss. Offset mapping must be obtained
    from exact tokenizer input (expanded template) and verified by the runner.
    Prompt/EOS/other special token handling is a separate runner responsibility.
    """
    return [any(b>answer_start+s and a<answer_start+e for s,e in spans) if b>a else False for a,b in offsets]
