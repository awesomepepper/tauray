from common import *

if __name__=='__main__':
    baseline=read(Path('/ssd5/syq/scf-h16-pt-20261128/h16-pt/config.json'))
    keys=('epochs','final_epoch','seed','train_pairs','global_pair_batch','global_eye_batch','micro_pair_batch',
          'updates_per_epoch','planned_updates','scheduler_points','scheduler_interval_updates','learning_rate_max',
          'lr_warmup','weight_decay','gradient_clip','msssim_weights','full_frame','height','width','precision',
          'freeze','validation','test_selection','compile','scaler_init','pt_data_root')
    assert all(CONFIG[k]==baseline[k] for k in keys)
    assert CONFIG['world_size']==2 and CONFIG['gradient_accumulation']*2==CONFIG['global_pair_batch']==8
    assert CONFIG['source_scale']==CONFIG['return_scale']==1 and CONFIG['local_fusion'] is None
    assert read(RUN/'audits/pt-data.json')['geometry_scale']==1
    assert CONFIG['planned_updates']==400*120 and CONFIG['resume_training_checkpoint'] is None
    write(RUN/'audits/protocol.json',dict(complete=True,shared_pt_protocol_keys=keys,world_size=2,accumulation=4,
            global_pair_batch=8,planned_updates=48000,model_id=MODEL_ID,official_weight_sha256=sha(parent.WEIGHT)))
