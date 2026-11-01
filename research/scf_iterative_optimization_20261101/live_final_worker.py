"""Live protocol with the packaged backend; selectable async camera constants."""
from exp_common import *
from types import SimpleNamespace
packaged=module('packaged_geometry',R/'research/stereo_oidn/stereo_oidn/inference_geometry.py')
live=module('live_packaged',P/'live_worker.py')
live.vismod=SimpleNamespace(Visibility=lambda _:packaged.Visibility(P/'repo-build/libvisibility.so'))
live.geommod=SimpleNamespace(Geometry=lambda _:packaged.Geometry(P/'repo-build/libgeometry.so'))
def camera_update(p,cameras):
    use_async=os.environ.get('CAMERA_ASYNC','0')=='1'
    packaged.update_camera(p,cameras,async_copy=use_async,storage=getattr(p,'camera_storage',None) if use_async else None)
live.camera=SimpleNamespace(update=camera_update)
if __name__=='__main__':live.main()
