from pathlib import Path
import json,hashlib,zipfile,time
out=Path('/ssd7/syq/stereo-oidn-migration/outputs/vr-fullres-report-20261112');p=out/'REPORT.html';s=p.read_text()
s=s.replace('不能将本轮录制 FPS 当作无录制开销的性能成绩。','不能将本轮录制 FPS 当作无录制开销的性能成绩。额外读回时间也改变了下一帧相机的采样时刻，因此新旧视频的闪烁强弱不能直接归因于分辨率。本报告采用同一条新序列的原尺寸与缩小对照控制这个因素。')
observed='<h2>抽查发现与结论边界</h2><p>已人工检查 kitchen / H8 约 5 秒的原尺寸 PNG：输入存在明显随机噪声，模型输出中的窗框、台面物体及橱柜细节在 4 倍缩小对照中明显变软。bathroom / H16 同时刻的细密地砖网格在缩小对照中呈现模糊及纹理混叠。因此旧缩小预览不适合单独判断这些细节的质量。上述是单帧空间证据，不证明其运动闪烁一定由缩小导致，也不排除渲染采样、ReSTIR 历史变化或逐帧降噪的影响。</p><p>本轮提供编码前同帧对照与连续诊断视频，但没有做运动补偿残差、参考图质量指标或抗锯齿消融。尚不能确认三个模型中哪一个时间稳定性更好，或各原因分别贡献了多少闪烁。</p>'
if '<h2>抽查发现与结论边界</h2>' not in s:s=s.replace('<h2>判读方式及下一步</h2>',observed+'<h2>判读方式及下一步</h2>')
p.write_text(s)
files=sorted(q for q in out.rglob('*') if q.is_file() and q.suffix!='.log' and q.name!='MANIFEST.json')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
(out/'MANIFEST.json').write_text(json.dumps([dict(path=str(q.relative_to(out)),bytes=q.stat().st_size,sha256=sha(q)) for q in files],indent=2));files.append(out/'MANIFEST.json')
zpath=Path('/ssd7/syq/transfer/vr-fullres-H8-H16-RT-MonoFT-20261112.zip');tmp=zpath.with_suffix('.partial.zip')
with zipfile.ZipFile(tmp,'w',allowZip64=True) as z:
 for q in files:z.write(q,'vr-fullres-report-20261112/'+str(q.relative_to(out)),compress_type=zipfile.ZIP_STORED if q.suffix in ['.mp4','.png'] else zipfile.ZIP_DEFLATED)
with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
tmp.replace(zpath);zpath.with_suffix('.zip.sha256').write_text(sha(zpath)+'  '+zpath.name+'\n');print('FINAL',zpath,round(zpath.stat().st_size/1024**3,2),'GiB')
