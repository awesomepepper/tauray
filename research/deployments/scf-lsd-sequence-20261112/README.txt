SCF H1/H2 LS-D sequential deployment, 2026-11-12.

Model implementation: ../../stereo_oidn/stereo_oidn/scf_h2_localskip_model.py
Runtime controller and plan:
  /ssd7/syq/stereo-oidn-migration/outputs/scf-lsd-sequence-20261112

common.py, parent_common.py, train.py, evaluate.py, audit_data.py,
freeze_sources.py and validate_launch.py are deployment source templates.
Their deployed copies live beside each experiment config.json and frozen
code/stereo_oidn package in h2-on, h1-off and h2-off under the runtime root.
The test_model_h1.py and test_model_h2.py templates are deployed as test_model.py.
Original H1 reuse-on retains its prior immutable trainer and model snapshot;
the queue supplies the explicit two-GPU world-size migration arguments.
See RUNBOOK.txt and the runtime audits for validation and pause/resume details.
No trained smoke checkpoint is used for a fresh formal experiment.
