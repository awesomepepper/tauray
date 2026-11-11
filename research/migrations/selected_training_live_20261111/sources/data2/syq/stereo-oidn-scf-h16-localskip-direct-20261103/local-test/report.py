"""Fixed local sets and matching full-cohort metrics, no ROI reselection."""
from pathlib import Path
import sys,json,hashlib,csv,math,time
import numpy as np
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent
OLD=Path('/data3/syq/stereo-oidn-error-maps-20261018/scf-h4-trained-20261026')
H8=Path('/data2/syq/stereo-oidn-h8-global-local-20261101')
EXP=Path('/data2/syq/stereo-oidn-scf-h16-localskip-direct-20261103/on')
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
info=read(P/'local/complete.json');assert info['complete'] and sha(info['checkpoint']['path'])==info['checkpoint']['sha256']
prior=read(H8/'local-comparison.json');arrays={};sources={}
for scene,files in prior['provenance'].items():
    arrays[scene]={}
    for k in ('mono','h4','h8'):
        f=files[k];assert sha(f['path'])==f['sha256']
        a=np.load(f['path'],mmap_mode='r');arrays[scene][k]=a[1] if k=='mono' else a
    f=P/'local'/scene/'srgb_pixel_rmse.npy';a=np.load(f,mmap_mode='r')
    assert np.isfinite(a).all() and a.shape==(2,1760,1680);arrays[scene]['local']=a
    s=read(P/'local'/scene/'sample.json');h=read(H8/'h8'/scene/'sample.json')
    assert s['sample']==h['sample'] and s['exposure']==h['exposure']
    sources[scene]=dict(baselines={k:files[k] for k in ('mono','h4','h8')},local=dict(path=str(f),sha256=sha(f)),sample=s['sample'])
    old16=Path('/data2/syq/stereo-oidn-h16-global-local-20261103')/'h16'/scene/'srgb_pixel_rmse.npy'
    meta16=read(old16.parent/'sample.json');assert meta16['sample']==s['sample'] and meta16['exposure']==s['exposure']
    sources[scene]['baselines']['h16']=dict(path=str(old16),sha256=sha(old16))
    arrays[scene]['h16']=np.load(old16,mmap_mode='r')
rmse=lambda a:float(np.sqrt(np.mean(a.astype(np.float64)**2)))
def calculate(rs):
    out=[]
    for r in rs:
        eye=r.get('eye','left');e=0 if eye=='left' else 1;x,y,x1,y1=r['box'];a=arrays[r['scene']]
        row={k:r[k] for k in ('label','scene','box','category','description') if k in r};row['eye']=eye
        row.update({k:rmse(a[k][e,y:y1,x:x1]) for k in ('mono','h4','h8','h16','local')})
        for k in ('mono','h4','h8','h16'):row['local_vs_'+k+'_pct']=(row['local']/row[k]-1)*100
        out.append(row)
    return out
def aggregate(rs):
    v={k:float(np.sqrt(np.mean([r[k]**2 for r in rs]))) for k in ('mono','h4','h8','h16','local')}
    out=dict(count=len(rs),**v)
    for k in ('mono','h4','h8','h16'):
        out['local_vs_'+k+'_pct']=(v['local']/v[k]-1)*100
        out['local_better_'+k]=sum(r['local']<r[k] for r in rs)
    out['improves_h8_over1pct']=sum(r['local_vs_h8_pct'] < -1 for r in rs)
    out['worsens_h8_over1pct']=sum(r['local_vs_h8_pct'] > 1 for r in rs)
    return out
historical=calculate(prior['regions'])
for r,old in zip(historical,prior['regions']):
    for k in ('mono','h4','h8'):assert abs(r[k]-old[k])<1e-8
newset=calculate(read('/data2/syq/stereo-oidn-h8-mono-regressions-20261101/results.json')['regions'])
kitchen=calculate([dict(r,scene='kitchen') for r in read('/data2/syq/stereo-oidn-kitchen-h8-h4-20261101/focus.json')])
local=dict(checkpoint=info['checkpoint'],historical30=dict(regions=historical,pooled=aggregate(historical),
    categories={k:aggregate([r for r in historical if r['category']==k]) for k in dict.fromkeys(r['category'] for r in historical)},
    scenes={s:aggregate([r for r in historical if r['scene']==s]) for s in arrays}),
    h8_regression30=dict(regions=newset,pooled=aggregate(newset)),kitchen_AF=kitchen,sources=sources,
    note='Frozen previously selected regression ROIs; not unbiased/independent samples. Full-frame inference then crop. Local metric is sRGB RMSE only, lower better. No repeat-training significance claim.')
write(P/'local-results.json',local)
for name,rows in [('historical30',historical),('h8-regression30',newset),('kitchen-AF',kitchen)]:
    with (P/f'{name}.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
roots={'h4':Path('/data2/syq/stereo-oidn-scf-h4-20261020/on'),
       'h8':Path('/data3/syq/stereo-oidn-scf-h8-20261028/on'),
       'h8-local':Path('/data2/syq/stereo-oidn-scf-h8-localskip-direct-20261101/on'),'h16':Path('/data2/syq/stereo-oidn-scf-h16-20261102/on'),'local':EXP}
keys={'h4':'scf-h4-on','h8':'scf-h8-on','h8-local':'scf-h8-local-direct-on','h16':'scf-h16-on','local':'scf-h16-local-direct-on'}
reports={k:read(root/'results-summary.json') for k,root in roots.items()}
for k,r in reports.items():assert r['complete'] and r['epoch']==2000 and sha(r['checkpoint']['path'])==r['checkpoint']['sha256']
assert reports['local']['checkpoint']==info['checkpoint']
globalrows=[];deltas={}
for layer in ('kitchen','oldnoise','newnoise','newpose'):
    ids=None
    for k,root in roots.items():
        s=read(root/'evaluation/epoch-2000'/layer/'summary.json');assert s['complete'] and s['checkpoint']==reports[k]['checkpoint']
        if ids is None:ids=set(s['samples'])
        else:assert set(s['samples'])==ids
    vals={k:reports[k]['results'][layer][keys[k]] for k in roots}
    vals.update({k:reports['local']['results'][layer][v] for k,v in [('noisy','noisy'),('official','official-weight'),('mono','mono-ft-on')]})
    for k in ('noisy','official','mono','h4','h8','h8-local','h16','local'):
        v=vals[k];globalrows.append(dict(cohort=layer,model=k,pairs=len(ids),hdr_rmse=v['hdr_rmse'],psnr=v['psnr'],ssim=v['ssim']))
    a,b=vals['h8'],vals['local'];deltas[layer]=dict(hdr_rmse_pct=(b['hdr_rmse']/a['hdr_rmse']-1)*100,psnr=b['psnr']-a['psnr'],ssim=b['ssim']-a['ssim'])
write(P/'global-results.json',dict(rows=globalrows,local_minus_h8=deltas,checkpoints={k:r['checkpoint'] for k,r in reports.items()}))
with (P/'global-results.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(globalrows[0]));w.writeheader();w.writerows(globalrows)
sys.path.insert(0,str(OLD));from export import palette
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
def heat(a):return Image.fromarray(palette()[(np.clip(a/.1,0,1)*255).astype(np.uint8)])
def diff(a):
    v=np.clip(a/.02,-1,1);rgb=np.ones((*v.shape,3),np.float32)
    rgb[...,0]-=np.maximum(-v,0)*.85;rgb[...,1]-=np.abs(v)*.75;rgb[...,2]-=np.maximum(v,0)*.85
    return Image.fromarray((rgb*255).astype(np.uint8))
def sheet(rows,name):
    im=Image.new('RGB',(2240,90+len(rows)*390+75),'white');d=ImageDraw.Draw(im)
    d.text((10,8),'SCF H16 LocalSkip-Direct WideCanvas | reuse-on epoch2000 | fixed historical regions, no reselection',font=font,fill='black')
    d.text((10,32),'Error [0,0.1]; difference [-0.02,+0.02]. BLUE: LocalSkip better than H16; RED: worse. Full-frame inference then crop.',font=font,fill='black')
    for i,r in enumerate(rows):
        e=0 if r['eye']=='left' else 1;x,y,x1,y1=r['box'];yy=80+390*i;a=arrays[r['scene']]
        d.text((10,yy),f"{r['label']} | {r['scene']} {r['eye']} | Mono {r['mono']:.5f} H4 {r['h4']:.5f} H8 {r['h8']:.5f} H16 {r['h16']:.5f} Local {r['local']:.5f} | vs H8 {r['local_vs_h8_pct']:+.1f}% vs Mono {r['local_vs_mono_pct']:+.1f}%",font=font,fill='black')
        layer='kitchen' if r['scene']=='kitchen' else 'newnoise'
        ref=Image.open(OLD.parent/'on'/layer/r['scene']/f"{r['eye']}-reference.png").crop(r['box'])
        tiles=[ref]+[heat(a[k][e,y:y1,x:x1]) for k in ('mono','h4','h8','h16','local')]+[diff(a['local'][e,y:y1,x:x1]-a['h16'][e,y:y1,x:x1])]
        for j,(label,tile) in enumerate(zip(('Reference','Mono-FT error','H4 error','H8 error','H16 error','H16 LocalSkip error','Difference: LocalSkip - H16'),tiles)):
            d.text((j*320+6,yy+24),label,font=font,fill='black');im.paste(tile.resize((320,320),Image.Resampling.NEAREST),(j*320,yy+48))
    yy=90+len(rows)*390;im.paste(Image.fromarray(palette()[None,:,:]).resize((500,16)),(10,yy))
    im.paste(diff(np.linspace(-.02,.02,500,dtype=np.float32)[None,:]).resize((500,16)),(1100,yy))
    d.text((10,yy+22),'Error: 0                       0.05                       0.1',font=font,fill='black')
    d.text((1100,yy+22),'Difference: -0.02 (better)         0         +0.02 (worse)',font=font,fill='black')
    im.save(P/name)
images=[]
for i in range(6):
    name=f'historical-{i*5+1:02d}-{i*5+5:02d}.png';sheet(historical[i*5:i*5+5],name);images.append(name)
for i in range(6):
    name=f'h8-regression-{i*5+1:02d}-{i*5+5:02d}.png';sheet(newset[i*5:i*5+5],name);images.append(name)
sheet(kitchen,'kitchen-AF.png');images.append('kitchen-AF.png')
html='<!doctype html><meta charset="utf-8"><title>H16 global/local</title><style>body{font:16px sans-serif;margin:24px}img{max-width:100%}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:6px}</style><h1>SCF H16 LocalSkip-Direct WideCanvas／reuse-on／2000轮：全局与固定局部</h1><p>全局104对：kitchen32，旧姿态旧噪声24，旧姿态新噪声24，新姿态新噪声24。局部复用固定30处H4回归区域、固定30处H8回归区域和kitchen A–F；重叠选区不能当成独立样本。不重新选区。局部为sRGB RMSE，非HDR RMSE。训练后自动测试，仅评估质量，不报告性能。</p><table><tr><th>Cohort</th><th>Model</th><th>HDR RMSE</th><th>sRGB PSNR</th><th>sRGB SSIM</th></tr>'
for r in globalrows:html+=f"<tr><td>{r['cohort']}</td><td>{r['model']}</td><td>{r['hdr_rmse']:.6f}</td><td>{r['psnr']:.4f}</td><td>{r['ssim']:.6f}</td></tr>"
html+='</table>'
for name in images:html+=f'<h2>{name}</h2><a href="{name}"><img src="{name}"></a>'
html+='<p><a href="local-results.json">局部分类和逐ROI指标</a> · <a href="global-results.csv">全局CSV</a> · <a href="h8-regression30.csv">固定H8回归30处</a></p>'
(P/'index.html').write_text(html)
write(P/'complete.json',dict(complete=True,unix=time.time(),checkpoint=info['checkpoint'],global_pairs=104,local_pairs=7,
    historical_rois=30,h8_regression_rois=30,kitchen_rois=6,script_sha256=sha(__file__)))
print(json.dumps(dict(global_delta=deltas,historical30=local['historical30']['pooled'],categories=local['historical30']['categories'],
    h8_regression30=local['h8_regression30']['pooled'],kitchen_AF=kitchen),indent=2),flush=True)
