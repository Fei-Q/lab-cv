"""Shared local execution-documentation interface. No target fields in inputs."""
import json
SYSTEM = ('You document actual laboratory execution using sampled visual observations, specialist hypotheses, and the expected SOP. '
'Expected steps are not observations. Specialist labels and native scores may be incorrect. '
'Use recording-relative seconds, not timestamps relative to the sampled frames. '
'Preserve actual order, repetitions and gaps. Do not infer reagent identity, quantities, successful transfer, biochemical outcomes, or completion from the SOP alone. '
'Use native step labels from the supplied vocabulary; repeated occurrences are separate records. '
'Only describe execution within the requested interval. Return one compact JSON object, no markdown.')

def render(evidence):
    text = ('Reconstruct the actual step occurrences overlapping the requested interval. '
            'Use s (native step label), t ([start,end] in recording seconds, clipped to the interval), '
            'c ([start clipped,end clipped]), objects (unique involved object categories or null if unknown), '
            'execution (brief factual description of operations, or null if unsupported), '
            'result (observable outcome or null). Optional flags may identify supported uncertainty or discrepancies. '
            'Do not force steps into SOP order. If no step is supported, steps may be empty; '
            'if evidence is insufficient, state uncertainty rather than invent a step. '
            'The object and action lists are hypotheses, not exhaustive observations.\n'
            'Input evidence (frame labels refer to the corresponding images):\n')
    payload={k:v for k,v in evidence.items() if k not in ('schema_version','split','video_id','example_id','frames')}
    payload['frames']=[{'id':f['id'],'time_s':f['time_s']} for f in evidence['frames']]
    return {'system':SYSTEM,'user_text':text+json.dumps(payload,ensure_ascii=False,separators=(',',':'),allow_nan=False)}
