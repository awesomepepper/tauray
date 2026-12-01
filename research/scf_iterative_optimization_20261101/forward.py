from exp_common import *
import argparse
@t.inference_mode()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--scene',default='kitchen');ap.add_argument('--pose',default='p00');args=ap.parse_args()
    setup();native=r.Native(r.prior.seven_prep.PU)
    x,g,exp,target,s=old.sample(args.scene,args.pose);net=old.model()
    fp=prior.front.Front(native.g['PU_NORM_SCALE'],True)
    with np.load(s['sample_archive']['path']) as z:raw={k:t.from_numpy(z[k].copy()).cuda().float() for k in ('color','albedo','normal')}
    color=prep.clean_color(raw['color']);exp=fp.exposure(color);x=fp.pack(color,raw['albedo'],raw['normal'],exp)
    out=dict(scene=args.scene,pose=args.pose,variants={})
    with t.autocast('cuda',dtype=t.float16):
        a=adapter(net,native)
        for _ in range(6):ref=a(x,g)
        met=e.per_eye(ref,target,exp);out['reference']=met
        for name in ('base','roundtrip','input_only'):
            a=adapter(net,native);trunk=a.base.fn_trunk
            if name=='roundtrip':a.base.fn_trunk=lambda c:trunk(c.contiguous(memory_format=t.channels_last)).contiguous()
            if name=='input_only':a.base.fn_trunk=lambda c:trunk(c.contiguous(memory_format=t.channels_last))
            for _ in range(6):y=a(x,g)
            qm=e.per_eye(y,target,exp)
            events=[t.cuda.Event(enable_timing=True) for _ in range(10)];rows=[]
            for _ in range(10):
                a(x,g,events);events[-1].synchronize();rows.append([events[i].elapsed_time(events[i+1]) for i in range(9)])
            v=dict(metrics=qm,quality_pass=r.prior.quality(qm,met),timing=r.prior.timed(lambda:a(x,g)),stages={n:e.statistics.median(row[i] for row in rows) for i,n in enumerate(old.NAMES)})
            out['variants'][name]=v;print(name,v['quality_pass'],v['timing']['median'],v['stages'],flush=True)
    write(P/f'forward-{args.scene}-{args.pose}.json',out)
if __name__=='__main__':main()
