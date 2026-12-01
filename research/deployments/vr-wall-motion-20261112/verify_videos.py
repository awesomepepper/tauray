import json,subprocess,re,concurrent.futures
from pathlib import Path
import imageio_ffmpeg
OUT=Path('/ssd7/syq/stereo-oidn-migration/outputs/vr-wall-motion-linux-20261112')
SCENES=['kitchen','bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room'];MODELS=['H8','H16']
def verify(p):
 r=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-threads','2','-i',str(p),'-f','null','-'],capture_output=True,text=True)
 assert r.returncode==0,(p,r.stderr[-1000:])
 assert re.search(r'Duration: 00:00:10\.00',r.stderr),p
 assert re.search(r'frame=\s*600\b',r.stderr),p
 return dict(path=str(p),seconds=10,encoded_frames=600,decoded=True)
clips=[OUT/f'{s}.mp4' for s in SCENES]+[OUT/s/m/'stereo.mp4' for s in SCENES for m in MODELS]
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:checks=list(pool.map(verify,clips))
actual=[]
for s in SCENES:
 for m in MODELS:
  p=OUT/s/m;e=json.loads((p/'backend-evidence.json').read_text());revision=e['candidate']['linux_return']['revision'];assert revision==(6 if m=='H8' else 'h16-srgb-complete')
  r=json.loads((p/'complete.json').read_text());assert r['duration']==10
  actual.append(dict(scene=s,model=m,revision=revision,actual_motion_frames=r['frames']))
(OUT/'verification.json').write_text(json.dumps(dict(videos=checks,models=actual),indent=2))
html=['<!doctype html><meta charset="utf-8"><title>H8 / H16 真实时间运动</title><style>body{background:#181818;color:#eee;font:16px sans-serif;max-width:1100px;margin:auto}a{color:#8cf}video{width:100%;max-width:840px}</style><h1>七场景 H8 / H16 十秒运动视频</h1><p>同步后的 Linux H8 R6、H16 完整配置。上方 H8，下方 H16；每行左眼、右眼并排。相机按真实时间运动，各模型独立运行，按完成时间保持画面。60 fps 是视频封装帧率，重复画面不代表实际推理达到 60 fps，也没有插帧。</p><p>渲染分辨率为单眼 1680×1760；单模型预览视频为单眼 840×880，合成总览为单眼 420×440。预览读回开销包含在真实节奏中，PNG 编码和视频编码在录制结束后执行。</p>']
for s in SCENES:
 html.append(f'<h2>{s}</h2><video controls preload="metadata" src="{s}.mp4"></video><p><a href="{s}.mp4">下载对比视频</a> · <a href="{s}/H8/stereo.mp4">H8 双目视频</a> · <a href="{s}/H16/stereo.mp4">H16 双目视频</a></p>')
(OUT/'index.html').write_text('\n'.join(html));print('Verified',len(clips),'videos, all 10 seconds / 600 encoded frames')
