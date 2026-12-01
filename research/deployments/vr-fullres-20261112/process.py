import json,time,subprocess,hashlib,zipfile,re,html
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import imageio_ffmpeg
ROOT=Path('/ssd7/syq/stereo-oidn-migration');RAW=ROOT/'outputs/vr-fullres-20261112';OUT=ROOT/'outputs/vr-fullres-report-20261112';OUT.mkdir(exist_ok=True)
SCENES=['kitchen','bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room'];MODELS=['H8','H16','RT-Balanced'];ff=imageio_ffmpeg.get_ffmpeg_exe()
def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def sampling(p):
 r=read(p/'recording.json');rows=[json.loads(x) for x in (p/'motion.jsonl').read_text().splitlines()];lookup={q['frame']:i for i,q in enumerate(r['frames'])}
 items=[(0,0.)]+[(lookup[q['frame']],q['complete_time_s']) for q in rows if q['complete_time_s']<9.999]
 items.append((items[-1][0],9.999));return r,rows,items

def encode(target,width,height,items,provider):
 terms=[f'eq(N,{i})*{round(pts*1000)/1000:.3f}' for i,(_,pts) in enumerate(items)]
 while len(terms)>1:terms=['('+terms[i]+'+'+terms[i+1]+')' if i+1<len(terms) else terms[i] for i in range(0,len(terms),2)]
 expr=terms[0]
 cmd=[ff,'-y','-loglevel','error','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{width}x{height}','-framerate','1000','-i','pipe:0','-vf',f"setpts='({expr})/TB'",'-fps_mode','vfr','-enc_time_base','1:1000','-video_track_timescale','1000','-c:v','libx264','-threads','4','-preset','ultrafast','-crf','14','-pix_fmt','yuv420p','-movflags','+faststart',str(target)]
 with target.with_suffix('.encode.log').open('w') as log:
  proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=log)
  try:
   for index,_ in items:proc.stdin.write(provider(index).tobytes())
   proc.stdin.close();assert proc.wait()==0,target
  finally:
   if proc.poll() is None:proc.terminate();proc.wait()
 test=subprocess.run([ff,'-threads','2','-i',str(target),'-f','null','-'],capture_output=True,text=True)
 assert test.returncode==0 and 'Duration: 00:00:10.00' in test.stderr,(target,test.stderr[-1000:])
 assert f'{width}x{height}' in test.stderr,target

def choose_roi(rgb):
 gray=np.asarray(Image.fromarray(rgb).convert('L'),dtype=np.float32);g=np.abs(np.diff(gray,axis=0,prepend=gray[:1]))+np.abs(np.diff(gray,axis=1,prepend=gray[:,:1]))
 # Choose a high-contrast region away from image boundaries and floor-dominated bottom.
 best=max((float(g[y:y+384,x:x+384].mean()),x,y) for y in range(352,1153,128) for x in range(128,1153,128))
 return best[1:]
results=[];roi_by_scene={}
for scene in SCENES:
 for model in MODELS:
  p=RAW/scene/model
  while not (p/'complete.json').exists():
   s=read(RAW/'status.json') if (RAW/'status.json').exists() else {}
   if s.get('phase')=='failed':raise RuntimeError(s)
   time.sleep(5)
  r,rows,items=sampling(p);n=len(r['frames']);shape=(n,2,1760,1680,3)
  output=np.memmap(p/'output.rgb',mode='r',dtype=np.uint8,shape=shape);noisy=np.memmap(p/'noisy.rgb',mode='r',dtype=np.uint8,shape=shape)
  dst=OUT/scene/model;dst.mkdir(parents=True,exist_ok=True)
  if scene not in roi_by_scene:
   i=min(items,key=lambda x:abs(x[1]-5))[0];roi_by_scene[scene]=choose_roi(output[i,0])
   overview=Image.fromarray(output[i,0]);draw=ImageDraw.Draw(overview);x,y=roi_by_scene[scene];draw.rectangle((x,y,x+384,y+384),outline='red',width=5);overview.save(OUT/f'{scene}-roi.png')
  x,y=roi_by_scene[scene]
  def crop(index,kind):return np.asarray((noisy if kind=='noisy' else output)[index,0,y:y+384,x:x+384])
  def reduced(a):return np.asarray(Image.fromarray(a).resize((96,96),Image.Resampling.BOX).resize((384,384),Image.Resampling.BILINEAR))
  def diag(index):
   a=crop(index,'output');return np.concatenate([crop(index,'noisy'),a,reduced(a)],axis=1)
  if not (dst/'encoded.json').exists():
   encode(dst/'stereo.mp4',3360,1760,items,lambda i:np.concatenate([output[i,0],output[i,1]],axis=1))
   encode(dst/'edge.mp4',1152,384,items,diag)
   write(dst/'encoded.json',dict(seconds=10,stereo=[3360,1760],per_eye=[1680,1760],variable_frame_rate=True,timebase_ms=1,codec='H264 CRF14 yuv420p; not lossless',verified_decode=True))
  samples=[]
  for target in [1.,5.,9.5]:
   i,pts=min(items,key=lambda v:abs(v[1]-target));a=crop(i,'output');b=reduced(a)
   Image.fromarray(diag(i)).save(dst/f'edge-{target:g}s.png')
   samples.append(dict(display_time=pts,frame=r['frames'][i]['frame'],resize_rgb_mae=float(np.abs(a.astype(np.float32)-b.astype(np.float32)).mean())))
  for name in ['complete.json','model.json','backend-evidence.json','runtime-receipt.json','motion.jsonl','recording.json']:(dst/name).write_bytes((p/name).read_bytes())
  dt=np.diff([0]+[z['complete_time_s'] for z in rows]);overhead=[z['capture_pre_ms']+z['capture_post_ms'] for z in r['frames']]
  results.append(dict(scene=scene,model=model,frames=len(rows),median_frame_ms=float(np.median(dt)*1000),p95_frame_ms=float(np.quantile(dt,.95)*1000),median_capture_ms=float(np.median(overhead)),roi=[x,y,384,384],samples=samples,mean_resize_rgb_mae=float(np.mean([v['resize_rgb_mae'] for v in samples]))))
  write(OUT/'analysis.json',results);print('ENCODED',scene,model,flush=True)
  del output,noisy
# Two separate comparison pages; source videos retain native resolution.
style='<style>body{background:#171717;color:#eee;font:16px sans-serif;max-width:1400px;margin:20px auto}a{color:#8cf}video,img{max-width:100%}table{border-collapse:collapse}td,th{padding:6px;border:1px solid #555}</style>'
for model,other in [('H8','H16'),('H16','H8')]:
 lines=['<!doctype html><meta charset="utf-8">'+style,f'<h1>{model} vs RT Balanced（Mono-FT）— 原分辨率</h1>',f'<a href="{other}.html">{other} 对比页</a> · <a href="REPORT.html">测试报告及边缘诊断</a>', '<p>视频源为双目 3360×1760，单眼 1680×1760；网页按屏幕缩放显示，下载源文件可按 1:1 查看。每段 10 秒，保留真实完成时间，可变帧率、不插帧。RT 基线使用 Mono-FT on epoch 2000 权重和双目共同曝光。三个模型独立运行，帧时间及相机采样不完全相同。</p>']
 for k,scene in enumerate(SCENES):
  lines += [f'<h2>{scene}</h2><button onclick="playPair({k})">同步播放两段</button> <button onclick="pausePair({k})">暂停</button>',f'<h3>{model}</h3><video id="a{k}" controls preload="metadata" src="{scene}/{model}/stereo.mp4"></video>',f'<h3>RT Balanced（Mono-FT）</h3><video id="b{k}" controls preload="metadata" src="{scene}/RT-Balanced/stereo.mp4"></video>',f'<p><a href="{scene}/{model}/stereo.mp4">下载 {model} 原分辨率视频</a> · <a href="{scene}/RT-Balanced/stereo.mp4">下载 RT 原分辨率视频</a></p>']
 lines.append('<script>function pausePair(k){document.getElementById("a"+k).pause();document.getElementById("b"+k).pause()}async function playPair(k){let a=document.getElementById("a"+k),b=document.getElementById("b"+k);a.currentTime=b.currentTime=0;await Promise.all([a.play(),b.play()])}</script>')
 (OUT/f'{model}.html').write_text('\n'.join(lines))
lines=['<!doctype html><meta charset="utf-8">'+style,'<h1>原分辨率运动质量检查报告</h1>','<p><a href="H8.html">H8 对比页</a> · <a href="H16.html">H16 对比页</a></p>',
'<h2>本轮能确认什么</h2><p>三个模型均在单眼 1680×1760 上渲染和降噪，本轮视频源保留该空间分辨率。此前的单眼 420×440 合成预览有两次空间缩小，不能用于细小边缘的最终质量判断。本轮同时保留每帧降噪前和降噪后的原尺寸 RGB 数据，并提供同帧、同位置的无损 PNG 对照。</p>',
'<p>这里没有进行 TAA 开关、ReSTIR 复用开关或高采样参考的配对消融，因此不能据此断定闪烁全部由缺少抗锯齿造成，也不能给模型作时间稳定性排名。相机真实运动本身就会造成屏幕像素变化；报告没有把未对齐的逐帧差值当作闪烁指标。</p>',
'<h2>协议与显示限制</h2><p>七场景，每个模型 30 帧静止预热后录制 10 秒；相机按真实时间执行振幅 5 cm 平移和 8° 转头，周期 4 秒。ReSTIR 跨眼及时间复用开启，TAA 关闭；每帧的当前姿态在上一帧完成后采样。曝光固定在各场景先前确定的显示值，Reinhard 后转 sRGB。输入/输出 RGB8 在同一帧保存，写盘及编码在录制结束后执行。保存输入和原尺寸输出会增加读回开销，下面明确列出，不能将本轮录制 FPS 当作无录制开销的性能成绩。额外读回时间也改变了下一帧的相机采样时刻，因此新旧视频的闪烁强弱不能直接归因于分辨率；本报告采用同一条新序列的原尺寸与缩小对照控制这个因素。</p>',
'<p>MP4 为 H.264 CRF14 / YUV420，有损编码，保留空间尺寸并不意味着逐像素无损；边缘 PNG 直接来自编码前 RGB，可用于排除视频编码影响。RGB 原始序列保留在服务器 vr-fullres-20261112 对应目录。网页可能按屏幕宽度缩放，请下载视频或打开 PNG 按原尺寸查看。</p>',
'<h2>录制统计与缩小影响</h2><p>缩小差异为三个采样时刻、选定 384×384 左眼区域中，原输出与 4 倍 BOX 缩小后 BILINEAR 放大的 RGB 平均绝对差（0–255）。这是受控空间缩小造成的显示差异，不是模型质量分数，也不是旧视频编解码的逐像素复现。</p><table><tr><th>场景</th><th>模型</th><th>实际运动帧数</th><th>整帧中位/P95 ms</th><th>采集开销中位 ms</th><th>缩小差异 MAE</th></tr>']
for r in results:lines.append(f"<tr><td>{r['scene']}</td><td>{r['model']}</td><td>{r['frames']}</td><td>{r['median_frame_ms']:.2f} / {r['p95_frame_ms']:.2f}</td><td>{r['median_capture_ms']:.2f}</td><td>{r['mean_resize_rgb_mae']:.2f}</td></tr>")
lines+=['</table><h2>边缘诊断</h2><p>按 H8 在约 5 秒时的左眼高梯度区域选取固定 ROI，各模型使用同一屏幕坐标。每个诊断画面从左到右：降噪前输入、原尺寸模型输出、4 倍缩小再放大的输出。三个时刻的 PNG 无损；诊断视频与源视频采用相同完成时间。固定屏幕区域中的物体会随相机运动，区域移动本身不能解释为闪烁。</p>']
for scene in SCENES:
 lines.append(f'<h3>{scene}</h3><a href="{scene}-roi.png">查看 ROI 在完整左眼中的位置</a>')
 for model in MODELS:
  lines.append(f'<h4>{model}</h4><video controls preload="metadata" src="{scene}/{model}/edge.mp4"></video>')
  for t in [1,5,9.5]:lines.append(f'<a href="{scene}/{model}/edge-{t:g}s.png">约 {t:g} 秒无损边缘对照</a> · ')
lines+=['<h2>判读方式及下一步</h2><p>若原尺寸输入已有轮廓跳动，说明问题至少存在于渲染输入端，应进一步区分覆盖采样、ReSTIR 历史有效性和遮挡变化；若输入轮廓稳定而输出新增波动，再检查逐帧降噪响应。若主要变化出现在缩小对照或 MP4 中，应分别排查缩小滤波和视频编码。上述是诊断路径，不是本轮已完成的因果证明。下一项有判别力的小测试是固定同一轨迹、种子和姿态采样，只改变抗锯齿配置，并对照编码前连续帧。</p>']
(OUT/'REPORT.html').write_text('\n'.join(lines));write(OUT/'status.json',dict(phase='complete',cases=len(results),native_videos=21,diagnostic_videos=21,raw_root=str(RAW)))
print('REPORT READY',OUT,flush=True)
# Package only deliverables and evidence, not the large uncompressed RGB capture archives.
(OUT/'README.txt').write_text('打开 H8.html 或 H16.html 查看原分辨率对比；打开 REPORT.html 查看报告和同帧边缘诊断。每段原视频为 3360×1760 双目（单眼 1680×1760），可变帧率，时长 10 秒。网页显示可能缩放；下载视频或打开 PNG 按 1:1 检查。视频为 H.264 CRF14 有损编码，PNG 来自编码前原尺寸 RGB。解压整个目录以保留相对链接。原始连续 RGB 留在服务器，未放入此下载包。\n')
for page in OUT.glob('*.html'):
 for ref in re.findall(r'(?:href|src)="([^"]+)"',page.read_text()):assert (OUT/ref).is_file(),ref
attempts=ROOT/'outputs/scf-h1-lsd-on-20261111/results/attempts';attempt=max(attempts.iterdir(),key=lambda p:p.stat().st_mtime)
if (attempt/'resume.json').exists():write(OUT/'training-resume-record.json',dict(attempt=str(attempt),resume=read(attempt/'resume.json')))
files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.suffix!='.log' and p.name!='MANIFEST.json')
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
write(OUT/'MANIFEST.json',[dict(path=str(p.relative_to(OUT)),bytes=p.stat().st_size,sha256=digest(p)) for p in files]);files.append(OUT/'MANIFEST.json')
zpath=Path('/ssd7/syq/transfer/vr-fullres-H8-H16-RT-MonoFT-20261112.zip');tmp=zpath.with_suffix('.partial.zip')
with zipfile.ZipFile(tmp,'w',allowZip64=True) as z:
 for p in files:z.write(p,'vr-fullres-report-20261112/'+str(p.relative_to(OUT)),compress_type=zipfile.ZIP_STORED if p.suffix in ['.mp4','.png'] else zipfile.ZIP_DEFLATED)
with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
tmp.replace(zpath);zpath.with_suffix('.zip.sha256').write_text(digest(zpath)+'  '+zpath.name+'\n');print('PACKAGE READY',zpath,round(zpath.stat().st_size/1024**2,1),'MiB',flush=True)
