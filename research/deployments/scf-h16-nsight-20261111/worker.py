from pathlib import Path
import sys,runpy,experiment
sys.modules['experiment']=experiment
import os,json
if os.environ.get('SCF_H16_OPT','0')=='1':
    import tune_rtx4090_convolutions as tuning
    def fixed_tiles(pipe,inputs,cameras,out,meter):
        path=experiment.P/'outputs/scf-h16-nsight-20261111/baseline/kitchen-p00-scf-h16-on/convolution-tuning.json'
        record=json.loads(path.read_text());choices={tuple(v['shape']):v['selected_tile'] for v in record['shapes']}
        original=pipe.ad.native.conv
        def selected(x,w,b,relu=True,tile=1):
            return original(x,w,b,relu,choices.get((x.shape[0],x.shape[1],x.shape[2],x.shape[3],w.shape[0]),tile))
        pipe.ad.native.conv=selected
        record.update(source='Fixed baseline tile choices; two tail shapes use cuDNN when enabled',baseline_path=str(path),full_model_quality_gate_pending=True)
        (Path(out)/'convolution-tuning.json').write_text(json.dumps(record,indent=2)+'\n')
    tuning.tune_native=fixed_tiles
runpy.run_path(str(Path(__file__).resolve().parent.parent/'rtx4090-benchmark/worker.py'),run_name='__main__')
