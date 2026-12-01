"""Predeclared contiguous scoring windows for all seven scenes."""
VERSION = 'vr-windows-v2-paired'
RETURN = 'lateral_paired_return'
RETURN_POSES = {i:119-i for i in range(71,78)}
WINDOWS = {
    'static': {'static': list(range(30, 120))},
    'lateral': {'right': list(range(43, 49)), 'left': list(range(72, 78))},
    'turn_stop': {'turning': list(range(49, 55)), 'stopped': list(range(75, 81))},
}
def scored(t):
    return [i for frames in WINDOWS[t].values() for i in frames]

def support(t):
    return sorted({j for i in scored(t) for j in (i-1, i)})

def apply_protocol(p):
    p.update(version=VERSION,scoring_windows=WINDOWS,
             paired_lateral=dict(left_capture=RETURN,left_to_outward_pose=RETURN_POSES,video_trajectory="original continuous lateral"),
             measured_frames_by_trajectory={t:scored(t) for t in WINDOWS},
             captured_measurement_frames=list(range(30,120)),
             video_frames=list(range(30,120)),
             completion='Static 90 frames and the four predeclared dynamic windows must pass numerical acceptance. Continuous 90-frame video scores are reported with independent-half sensitivity; unstable dynamic JOD is flagged.')
    p.pop('measured_frames',None)
    a=p['reference']['adaptive_continuation']
    for key in ('local_probe_frames','full_validation_frames','failure_policy'):
        a.pop(key,None)
    a.update(numerical_windows=WINDOWS,previous_frame_support={t:support(t) for t in WINDOWS},dynamic_jod_triggers_refinement=False)
    return p
