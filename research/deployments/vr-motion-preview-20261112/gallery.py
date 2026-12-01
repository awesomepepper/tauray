from PIL import Image,ImageDraw
from run import OUT,SCENES,MODELS,FRAMES
labels=['Noisy']+MODELS
html=['<!doctype html><meta charset="utf-8"><title>Motion preview</title><style>body{background:#181818;color:#eee;font:16px sans-serif}img{max-width:100%}table{table-layout:fixed;width:100%}td{width:14.28%}a{color:#8cf}</style><h1>Seven-scene stereo motion preview</h1><p>Continuous ReSTIR history; 90 Hz pose samples; 5 cm lateral + 8 deg yaw; full-resolution inference. No reference or quality metrics. Each scene uses one fixed display exposure for every method, frame and eye.</p>']
html.append('<p>场景：'+' · '.join(f'<a href="#{s}">{s}</a>' for s in SCENES)+'</p><p>每场景 8 个时刻，左右眼分别显示；点击图片打开原分辨率 PNG。Noisy 为降噪前输入。</p>')
for scene in SCENES:
 html.append(f'<h2 id="{scene}">{scene}</h2><a href="{scene}-comparison.jpg">下载本场景总览</a>');sheet=Image.new('RGB',(7*360,len(FRAMES)*2*405),(25,25,25));draw=ImageDraw.Draw(sheet)
 for fi,frame in enumerate(FRAMES):
  for ei,eye in enumerate(['left','right']):
   row=fi*2+ei;html.append(f'<h3>Frame {frame} / {eye} / {(frame-30)/90*1000:.1f} ms after motion starts</h3><table><tr>')
   for col,label in enumerate(labels):
    path=f'{scene}/frame-{frame:03d}/{label.replace(" ","-")}-{eye}.png';im=Image.open(OUT/path);im.thumbnail((360,377));sheet.paste(im,(col*360,row*405+25));draw.text((col*360+4,row*405+5),f'{label} | f{frame} {eye}',fill='white')
    html.append(f'<td>{label}<br><a href="{path}"><img loading="lazy" src="{path}"></a></td>')
   html.append('</tr></table>')
 sheet.save(OUT/f'{scene}-comparison.jpg',quality=92)
(OUT/'index.html').write_text('\n'.join(html))
