"""Offline regression test; does not import model runtimes or execute GPU jobs."""
from pathlib import Path
from labcv_demo.replay import *
from labcv_demo.viewer import render_html
from labcv_demo.media import source_path

def main():
    root=Path(__file__).resolve().parent;assets=stage_inputs(root)
    staged=available_cases(assets)
    src=find_archive(root)
    if src:
        with zipfile.ZipFile(src) as z:
            # A declared v5 archive must never produce a three-example success.
            declared={x['case_id'] for x in json.loads(z.read('asset_manifest.json'))['cases']}
            if DEMO_CASE in declared or src.name.startswith('LabCV_demo_assets_private_v5'):
                assert set(staged)==set(CASES)
    for case in staged:
        p,m,x=load_example(assets,case);b,e,r=replay(p);verify_case(b);verify_case(e)
        h=render_html(m,x,b,e,r,p/'clip_preview.mp4',correction_consistency=(e['correction_score'].get('consistency') or {}).get('consistent'))
        assert '<details class="execution-log"><summary>View complete execution log' in h
        assert h.index('Compare procedural timelines') < h.index('View complete execution log') < h.index('Changes to specialist predictions') < h.index('How well do the predictions match the annotations?') < h.index('Inspect model inputs and output')
        assert case in h and 'Compare procedural timelines' in h and 'Model output · generated JSON' in h
        assert ('<video controls' in h)==(p/'clip_preview.mp4').exists()
        assert 'Changes reflected in the execution log' in h and 'Explicit corrections reported by the model' in h
        assert 'class="warn"' not in h
        if case=='P4_VALID_0007_03':
            assert '2 previously missed reference steps recovered.' in h
            assert '4 of 4 annotated steps matched by the output, compared with 2 by the input' in h
            assert '0 records</span>' in h
        if case==DEMO_CASE:
            assert e['checkpoint_step']==396 and e['schema_valid']
            assert e['correction_score']['by_operation']['insert']==[1,1,1]
            assert e['correction_score']['consistency']['consistent']
            assert '1 previously missed reference step recovered.' in h
            assert '3 of 3 annotated steps matched by the output, compared with 2 by the input' in h
            assert 'checkpoint step 396 (epoch 3)' in h
        print('PASS',case)
    all_scores=aggregate_archive(results_archive(root,assets))
    for label,name in [('B0','b0_full_metrics.json'),('E5','e5_full_metrics.json')]:
        m=read(assets/name);expected={f'Step F1 @ {t}':m['step'][str(t)]['f1'] for t in (.3,.5,.7)};expected.update({'Object F1':m['objects']['f1'],'Description token F1':m['description_token_overlap']['f1'],'Sequence edit similarity':m['sequence_accuracy']});assert all_scores[label]==expected
    print('PASS: all 272 case scores and 12 aggregate values match the archive')
if __name__=='__main__':main()
