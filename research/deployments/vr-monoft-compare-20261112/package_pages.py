from pathlib import Path
import json,subprocess,hashlib,zipfile,re,shutil
import imageio_ffmpeg
ROOT=Path('/ssd7/syq/stereo-oidn-migration');BASE=ROOT/'outputs/vr-wall-motion-linux-20261112';RT=ROOT/'outputs/vr-monoft-compare-20261112';OUT=ROOT/'outputs/vr-h8-h16-vs-rt-monoft-20261112';OUT.mkdir(exist_ok=True)
SCENES=['kitchen','bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room'];ff=imageio_ffmpeg.get_ffmpeg_exe()
assert json.loads((RT/'status.json').read_text())['phase']=='complete'
checks=[]
def verify(p):
 r=subprocess.run([ff,'-threads','2','-i',str(p),'-f','null','-'],capture_output=True,text=True);assert r.returncode==0 and 'Duration: 00:00:10.00' in r.stderr and re.search(r'frame=\s*600\b',r.stderr),p
 checks.append(dict(path=str(p.relative_to(OUT)),duration=10,encoded_frames=600,decode_passed=True))
for scene in SCENES:
 for model,source in [('H8',BASE/scene/'H8'),('H16',BASE/scene/'H16'),('RT-MonoFT',RT/scene/'RT-Balanced')]:
  dest=OUT/'sources'/scene/model;dest.mkdir(parents=True,exist_ok=True)
  for name in ['stereo.mp4','complete.json','motion.jsonl','recording.json','model.json','backend-evidence.json','runtime-receipt.json']:shutil.copy2(source/name,dest/name)
  if model=='RT-MonoFT':
   meta=json.loads((dest/'model.json').read_text());assert meta['quality']=='rt-balanced' and meta['weights']['sha256']=='fe53f2fbf18e642ff7e047bb02b0f3d2f5544a99cf6973fd99669dcab6fd43fc';verify(dest/'stereo.mp4')
 for model in ['H8','H16']:
  dest=OUT/model;dest.mkdir(exist_ok=True);p=dest/f'{scene}.mp4'
  subprocess.run([ff,'-y','-loglevel','error','-i',str(OUT/'sources'/scene/model/'stereo.mp4'),'-i',str(OUT/'sources'/scene/'RT-MonoFT/stereo.mp4'),'-filter_complex','[0:v]scale=840:440[a];[1:v]scale=840:440[b];[a][b]vstack[v]','-map','[v]','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p',str(p)],check=True);verify(p)
 print('PACKAGED',scene,flush=True)
for model,other in [('H8','H16'),('H16','H8')]:
 html=[f'<!doctype html><meta charset="utf-8"><title>{model} vs RT Balanced (Mono-FT)</title><style>body{{background:#181818;color:#eee;font:16px sans-serif;max-width:1000px;margin:auto}}a{{color:#8cf}}video{{width:100%;max-width:840px}}</style><h1>{model} vs RT Balanced（Mono-FT）</h1><a href="{other}.html">切换到 {other} 对比页</a><p>上排：{model}；下排：RT Balanced（加载 Mono-FT on / epoch 2000 权重）。每行左眼、右眼并排。此基线使用 OIDN 2.5.1 原生 RT Balanced，并沿用原服务器 Mono-FT 接入的双目共同曝光，不是官方默认权重版本。</p><p>每场景 10 秒。相机随真实时间运动，各模型独立运行；按实际输出完成时间保持画面，不插帧。视频封装为 60 fps，并不代表渲染与推理达到 60 fps。渲染分辨率单眼 1680×1760；单模型视频单眼 840×880；合成预览单眼 420×440。预览读回开销计入运行节奏，图片及视频编码在录制结束后执行。</p>']
 for scene in SCENES:html.append(f'<h2>{scene}</h2><video controls preload="metadata" src="{model}/{scene}.mp4"></video><p><a href="{model}/{scene}.mp4">下载对比视频</a> · <a href="sources/{scene}/{model}/stereo.mp4">{model} 单模型双目视频</a> · <a href="sources/{scene}/RT-MonoFT/stereo.mp4">RT Balanced（Mono-FT）双目视频</a></p>')
 (OUT/f'{model}.html').write_text('\n'.join(html))
(OUT/'verification.json').write_text(json.dumps(checks,indent=2))
(OUT/'README.txt').write_text('解压完整文件夹后打开 H8.html 或 H16.html。两个页面分别比较 H8、H16 与加载 Mono-FT 权重的 RT Balanced。每段 10 秒。上排 SCF，下排 RT Balanced（Mono-FT），每行左右眼并排。sources 中提供较高分辨率单模型视频和运行证据。基线不是官方默认权重。\n')
for page in OUT.glob('*.html'):
 for link in re.findall(r'(?:src|href)="([^"]+)"',page.read_text()):assert (OUT/link).is_file()
files=sorted(p for p in OUT.rglob('*') if p.is_file());manifest=[dict(path=str(p.relative_to(OUT)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files];(OUT/'MANIFEST.json').write_text(json.dumps(manifest,indent=2));files.append(OUT/'MANIFEST.json')
zpath=Path('/ssd7/syq/transfer/vr-H8-H16-vs-RT-MonoFT-10s-20261112.zip')
with zipfile.ZipFile(zpath,'w',allowZip64=True) as z:
 for p in files:z.write(p,'vr-H8-H16-vs-RT-MonoFT/'+str(p.relative_to(OUT)),compress_type=zipfile.ZIP_STORED if p.suffix=='.mp4' else zipfile.ZIP_DEFLATED)
with zipfile.ZipFile(zpath) as z:assert z.testzip() is None
sha=hashlib.sha256(zpath.read_bytes()).hexdigest();zpath.with_suffix('.zip.sha256').write_text(sha+'  '+zpath.name+'\n');print('ZIP',zpath,round(zpath.stat().st_size/1024**2,1),'MiB',sha,flush=True)
