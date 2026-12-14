"""Offline regression test; does not import model runtimes or execute GPU jobs."""
from pathlib import Path
from labcv_demo.replay import *
from labcv_demo.viewer import render_html
from labcv_demo.media import source_path

def main():
    root=Path(__file__).resolve().parent;assets=stage_inputs(root)
    for case in CASES:
        p,m,x=load_example(assets,case);b,e,r=replay(p);verify_case(b);verify_case(e)
        h=render_html(m,x,b,e,r,p/'clip_preview.mp4',correction_consistency=(e['correction_score'].get('consistency') or {}).get('consistent'))
        assert '<details class="execution-log"><summary>View complete execution log' in h
        assert h.index('Compare procedural timelines') < h.index('View complete execution log') < h.index('Corrections proposed by the model') < h.index('How well do the predictions match the annotations?') < h.index('Inspect model inputs and output')
        assert case in h and 'Compare procedural timelines' in h and 'Model output · generated JSON' in h
        assert ('<video controls' in h)==(p/'clip_preview.mp4').exists()
        print('PASS',case)
    all_scores=aggregate_archive(results_archive(root,assets))
    for label,name in [('B0','b0_full_metrics.json'),('E5','e5_full_metrics.json')]:
        m=read(assets/name);expected={f'Step F1 @ {t}':m['step'][str(t)]['f1'] for t in (.3,.5,.7)};expected.update({'Object F1':m['objects']['f1'],'Description token F1':m['description_token_overlap']['f1'],'Sequence edit similarity':m['sequence_accuracy']});assert all_scores[label]==expected
    print('PASS: all 272 case scores and 12 aggregate values match the archive')
if __name__=='__main__':main()
