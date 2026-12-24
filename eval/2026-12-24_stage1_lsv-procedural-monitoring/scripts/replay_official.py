"""CPU replay of complete native Stage 1 JSONL exports with the pinned official scorer."""
import argparse, json, math, zipfile
from common import upstream, paths

def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--root',required=True);p.add_argument('--archive',required=True)
    a=p.parse_args();get=upstream(paths(a.root)[0])
    with zipfile.ZipFile(a.archive) as z:
        summary=json.loads(z.read('native_summary.json'))
        for key,old in summary.items():
            model,task=key.split('/')
            t=get(task)
            # parse_record reconstructs the official fields from the saved raw response.
            rr=[t.parse_record(json.loads(line)) for line in z.read(f'exports/{model}/{task}/predictions.jsonl').splitlines()]
            assert len(rr)==old['expected']==old['recorded'],key
            value=t.score(rr)[t.primary_metric]
            expected=old['official_metrics'][t.primary_metric]
            if isinstance(value,(int,float)) and isinstance(expected,(int,float)):
                assert math.isclose(value,expected,rel_tol=1e-8,abs_tol=1e-10),(key,value,expected)
            else: assert value==expected,(key,value,expected)
            print(key,t.primary_metric,value,'MATCH')
if __name__=='__main__':main()
