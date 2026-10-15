"""Opt-in GPU regression: python pt_restir_gpu_regression.py EXE OUTPUT_DIR.

Requires numpy, a ray-tracing GPU and Vulkan validation layers. Generates its
own scenes; OUTPUT_DIR must not exist. Run with --no-validation only when the
layers are unavailable (this does not validate synchronization).
"""
import argparse
import base64
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess

import numpy as np


def fixture(root, name, count=1, angle=.8, partial=False):
    data = struct.pack('<24f6H', -1,-1,0, 1,-1,0, 1,1,0, -1,1,0,
                       0,0,1, 0,0,1, 0,0,1, 0,0,1, 0,1,2,0,2,3)
    lights = [{'type': 'directional', 'color': [1,.8,.6], 'intensity': 1/count}
              for _ in range(count)]
    nodes = [{'mesh': 0}, {'camera': 0, 'translation': [0,0,3]}]
    for i in range(count):
        theta = (-.35 if i == 0 else .35) if partial else 0
        if partial:
            lights[i]['color'] = [1,.1,.2] if i == 0 else [.2,.8,1]
        nodes.append({'rotation': [0,math.sin(theta/2),0,math.cos(theta/2)],
                      'extensions': {'KHR_lights_punctual': {'light': i},
                                     'TR_data': {'light': {'angle': angle}}}})
    scene = {
        'asset': {'version': '2.0'}, 'extensionsUsed': ['KHR_lights_punctual','TR_data'],
        'extensions': {'KHR_lights_punctual': {'lights': lights}},
        'buffers': [{'byteLength': len(data), 'uri': 'data:application/octet-stream;base64,' + base64.b64encode(data).decode()}],
        'bufferViews': [{'buffer': 0, 'byteOffset': o, 'byteLength': n} for o,n in [(0,48),(48,48),(96,12)]],
        'accessors': [
            {'bufferView': 0, 'componentType': 5126, 'count': 4, 'type': 'VEC3', 'min': [-1,-1,0], 'max': [1,1,0]},
            {'bufferView': 1, 'componentType': 5126, 'count': 4, 'type': 'VEC3'},
            {'bufferView': 2, 'componentType': 5123, 'count': 6, 'type': 'SCALAR'}],
        'materials': [{'pbrMetallicRoughness': {'baseColorFactor': [.8,.8,.8,1], 'metallicFactor': 0, 'roughnessFactor': 1}, 'doubleSided': True}],
        'meshes': [{'primitives': [{'attributes': {'POSITION': 0, 'NORMAL': 1}, 'indices': 2, 'material': 0}]}],
        'cameras': [{'type': 'perspective', 'perspective': {'yfov': .9, 'znear': .01, 'zfar': 100}}],
        'nodes': nodes, 'scenes': [{'nodes': list(range(len(nodes)))}], 'scene': 0,
    }
    path = root / (name + '.gltf')
    path.write_text(json.dumps(scene))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--no-validation', action='store_true')
    parser.add_argument('--skip-lights', action='store_true', help='Run only accumulation/reset and synchronization regressions')
    args = parser.parse_args()
    exe, root = args.exe.resolve(), args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    repo = Path(__file__).resolve().parents[1]
    summary = {}

    def run(name, scene, renderer='restir', extra=(), validation=False):
        dest = root / name
        dest.mkdir()
        cmd = [str(exe), '--display=headless', '--devices=0', '--width=96', '--height=64',
               '--camera-grid=1,1,0,0', '--denoiser=none', '--tonemap=linear', '--exposure=1',
               '--taa.sequence-length=1', '--film=point', '--force-double-sided=on',
               '--max-ray-depth=8', '--rng-seed=77123', '--sampler=sobol-z3',
               '--filetype=raw', '--format=rgba32', f'--headless={dest / "frame"}',
               '--timing=on', f'--timing-output={dest / "timing.txt"}',
               '--accumulation=off', f'--renderer={renderer}',
               f'--validation={"on" if validation else "off"}']
        if renderer == 'path-tracer':
            cmd += ['--frames=1', '--samples-per-pixel=4096', '--samples-per-pass=64']
        else:
            cmd += ['--frames=32', '--warmup-frames=16', '--restir.canonical-samples=1',
                    '--restir.spatial-samples=2', '--restir.temporal-reuse=on',
                    '--restir.shift-mapping-type=hybrid-shift']
        cmd += list(extra) + [str(scene)]
        (dest / 'command.json').write_text(json.dumps(cmd, indent=2))
        env = dict(os.environ)
        if validation:
            env['VK_LAYER_ENABLES'] = 'VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT'
        with (dest / 'render.log').open('w') as log:
            subprocess.run(cmd, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT,
                           timeout=300, check=True)
        log = (dest / 'render.log').read_text()
        assert not re.search(r'Validation Error|SYNC-HAZARD|VUID-', log), name + ': validation error'
        files = sorted(dest.glob('*.raw'), key=lambda p: tuple(int(s) for s in re.findall(r'\d+', p.stem)))
        assert files, name + ': no image output'
        if renderer == 'restir' and '--restir.temporal-reuse=off' not in extra:
            timings = (dest / 'timing.txt').read_text()
            active = sum(float(t) > .002 for t in re.findall(r'\[restir temporal\] ([\d.]+) ms', timings))
            assert active >= len(files)-3, name + ': temporal reuse was unexpectedly skipped'
        rgb = np.stack([np.fromfile(p, '<f4').reshape(-1,64,96,4)[...,:3] for p in files]).astype('float64')
        assert np.isfinite(rgb).all() and (rgb >= 0).all(), name + ': invalid RGB'
        summary[name] = {'mean': float((rgb @ [.2126,.7152,.0722]).mean()),
                         'surface_rgb': rgb[...,24:40,40:56,:].mean(axis=(0,1,2,3)).tolist(),
                         'frames': len(files), 'validation': validation}
        print(name, summary[name], flush=True)
        (root / 'summary.json').write_text(json.dumps(summary, indent=2))
        return rgb

    def surface(rgb):
        return rgb[...,24:40,40:56,:].mean(axis=(0,1,2,3))

    def close(actual, reference, tolerance=.025):
        np.testing.assert_allclose(surface(actual), surface(reference), rtol=tolerance, atol=1e-4)
        # Check the spatial distribution too: central-patch agreement alone
        # can hide dark regions elsewhere. Average 8x8 tiles and frames to
        # avoid treating individual Monte Carlo outliers as deterministic bias.
        def tiles(rgb):
            return rgb.mean(axis=0).reshape(-1, 8, 8, 12, 8, 3).mean(axis=(2, 4))
        a, b = tiles(actual), tiles(reference)
        relative_rmse = np.sqrt(np.mean((a-b)**2) / max(np.mean(b*b), 1e-12))
        assert relative_rmse < .1, ('whole-image tile RMSE', relative_rmse)

    single = fixture(root, 'single')
    split = fixture(root, 'split', count=8)
    canonical = ['--restir.canonical-samples=32', '--restir.spatial-samples=0', '--restir.temporal-reuse=off']
    if not args.skip_lights:
        reference = run('single-pt', single, 'path-tracer')
        close(run('split-pt', split, 'path-tracer'), reference, .001)
        close(run('split-canonical', split, extra=canonical), reference)
        close(run('split-hybrid', split), reference)
        for renderer in ('stereo-restir-v2', 'stereo-restir-v2.1'):
            close(run(renderer, split, renderer, ['--camera-grid=2,1,0.065,0']), reference)
        partial = fixture(root, 'partial', count=2, partial=True)
        envmap = root / 'uniform.hdr'
        envmap.write_bytes(b'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 2\n' + bytes([128,64,32,126])*4)
        colored = root / 'colored.hdr'
        colored.write_bytes(b'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 2\n' +
                            bytes([128,16,8,128, 8,128,16,127, 0,0,0,0, 16,32,128,128]))
        for label, extra in [('partial', []), ('partial-env', [f'--envmap={envmap}']),
                             ('partial-colored-env', [f'--envmap={colored}'])]:
            bsdf = run(label+'-bsdf', partial, 'path-tracer', extra + ['--sample-directional-lights=0', '--sample-envmap=0'])
            close(run(label+'-pt', partial, 'path-tracer', extra), bsdf)
            close(run(label+'-canonical', partial, extra=extra+canonical), bsdf)
            # Reused samples are correlated across pixels and time. Colored,
            # partially overlapping cones need more frames than the split test.
            close(run(label+'-hybrid', partial, extra=extra+['--frames=256']), bsdf)
        for count in (1,2):
            scene = fixture(root, f'delta{count}', count=count, angle=0)
            pt = run(f'delta{count}-pt', scene, 'path-tracer')
            close(run(f'delta{count}-hybrid', scene), pt)
    # Accumulation must average final output, not feed averages into reservoirs.
    for passes in (1,2):
        extra = ['--frames=16', '--warmup-frames=0', f'--restir.passes={passes}']
        off = run(f'average{passes}-off', single, extra=extra+[f'--camera-log={root / "camera"}'])
        on = run(f'average{passes}-on', single, extra=extra+['--accumulation=on'])
        expected = off.cumsum(axis=0) / np.arange(1,len(off)+1)[:,None,None,None,None]
        # The display path quantizes to FP16 before raw RGBA32 export.
        np.testing.assert_allclose(on, expected, rtol=.002, atol=2e-5)
        assert not np.array_equal(on[-1], off[-1]), 'accumulation was ignored'
    replay_path = root / 'camera.json'
    replay = json.loads(replay_path.read_text())
    for i, frame in enumerate(replay['frames']):
        frame['view'][12] += .02*i
    replay_path.write_text(json.dumps(replay))
    extra = ['--frames=16', '--warmup-frames=0', f'--camera-replay={replay_path}']
    off = run('moving-off', single, extra=extra)
    on = run('moving-on', single, extra=extra+['--accumulation=on'])
    np.testing.assert_allclose(on, off, rtol=.002, atol=2e-5)
    if not args.no_validation:
        extra = ['--frames=8', '--warmup-frames=0', '--taa.sequence-length=8']
        run('sync-pt', single, 'path-tracer', extra+['--samples-per-pixel=1','--samples-per-pass=1'], True)
        run('sync-restir', single, extra=extra+['--restir.passes=2','--accumulation=on'], validation=True)
        run('sync-stereo', single, 'stereo-restir-v2.1', extra+['--restir.passes=2','--camera-grid=2,1,0.065,0'], True)
        extra = ['--frames=8', '--warmup-frames=0']
        run('sync-raster-hybrid', single, 'restir-hybrid', extra, True)
        run('sync-svgf', single, extra=extra+['--denoiser=svgf','--restir.demodulated-output=on','--accumulation=on'], validation=True)
    print('All requested GPU regressions passed.', flush=True)


if __name__ == '__main__':
    main()
