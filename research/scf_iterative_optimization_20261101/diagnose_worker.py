from exp_common import *
live=module('live_diagnostic',P/'live_worker.py')
original=live.Pipeline.quality
def quality(self,a,cameras,scene,pose):
    d=P/'diagnostic';d.mkdir(exist_ok=True)
    np.savez_compressed(d/'raw-aovs.npz',**{k:v.cpu().numpy() for k,v in a.items()})
    write(d/'cameras.json',cameras)
    return original(self,a,cameras,scene,pose)
live.Pipeline.quality=quality
if __name__=='__main__':live.main()
