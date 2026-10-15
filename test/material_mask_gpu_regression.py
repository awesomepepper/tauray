"""Opt-in MASK semantics regression: python material_mask_gpu_regression.py EXE OUTPUT.

Requires NumPy, OpenEXR, a ray-tracing GPU, and validation layers unless
--no-validation is used. OUTPUT must not exist. No server capture patch needed.
Tests actual imported materials, primary any-hit, feature any-hit, ReSTIR
raster guides and ray-query shadow visibility; does not certify BLEND guides.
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
import sys
import zlib

import numpy as np


def png_alpha(alpha):
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>2I5B', 1, 1, 8, 6, 0, 0, 0)) +
            chunk(b'IDAT', zlib.compress(bytes([0, 255, 255, 255, alpha]))) + chunk(b'IEND', b''))


def fixture(root, name, alpha, cutoff, *, mode='MASK', texture=None, shadow=False):
    data = struct.pack('<24f6H', -4,-4,0, 4,-4,0, 4,4,0, -4,4,0,
                       0,0,1, 0,0,1, 0,0,1, 0,0,1, 0,1,2,0,2,3)
    colors = ([.8,.1,.2], [.2,.8,.1])
    materials = []
    for index, color in enumerate(colors):
        materials.append({'doubleSided': True, 'pbrMetallicRoughness': {
            # Black BSDF with IOR=1 isolates first-hit emission from lighting.
            'baseColorFactor': [*([0]*3 if not shadow else [.8]*3), alpha if index else 1],
            'metallicFactor': 0, 'roughnessFactor': 1},
            'emissiveFactor': color if not shadow else [0]*3,
            'extensions': {'KHR_materials_ior': {'ior': 1.0}}})
    materials[1]['alphaMode'] = mode
    if cutoff is not None:
        materials[1]['alphaCutoff'] = cutoff
    nodes = [{'mesh': 0}, {'mesh': 1, 'translation': [0,0,1],
                         'rotation': [0,math.sin(.1),0,math.cos(.1)]},
             {'camera': 0, 'translation': [0,0,3]}]
    if shadow:
        nodes[1] = {'mesh': 1, 'translation': [1,0,1], 'scale': [.12,.3,1]}
        nodes.append({'rotation': [0,math.sin(math.pi/8),0,math.cos(math.pi/8)],
                      'extensions': {'KHR_lights_punctual': {'light': 0}}})
        materials[1]['pbrMetallicRoughness']['baseColorFactor'] = [0,0,0,alpha]
    doc = {'asset': {'version': '2.0'}, 'extensionsUsed': ['KHR_materials_ior'],
           'buffers': [{'byteLength': len(data), 'uri': 'data:application/octet-stream;base64,' + base64.b64encode(data).decode()}],
           'bufferViews': [{'buffer': 0, 'byteOffset': o, 'byteLength': n} for o,n in [(0,48),(48,48),(96,12)]],
           'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': 4, 'type': 'VEC3', 'min': [-4,-4,0], 'max': [4,4,0]},
                         {'bufferView': 1, 'componentType': 5126, 'count': 4, 'type': 'VEC3'},
                         {'bufferView': 2, 'componentType': 5123, 'count': 6, 'type': 'SCALAR'}],
           'materials': materials,
           'meshes': [{'primitives': [{'attributes': {'POSITION': 0, 'NORMAL': 1}, 'indices': 2, 'material': i}]} for i in range(2)],
           'cameras': [{'type': 'perspective', 'perspective': {'yfov': .6, 'znear': .01, 'zfar': 100}}],
           'nodes': nodes, 'scenes': [{'nodes': list(range(len(nodes)))}], 'scene': 0}
    if shadow:
        doc['extensionsUsed'].append('KHR_lights_punctual')
        doc['extensions'] = {'KHR_lights_punctual': {'lights': [{'type': 'directional', 'intensity': 1, 'color': [1]*3}]}}
    if texture is not None:
        # Constant UV is sufficient for a constant-alpha texture and exercises
        # texture alpha multiplication independently from filtering/LOD.
        uv = struct.pack('<8f', *([.5]*8))
        doc['buffers'].append({'byteLength': len(uv), 'uri': 'data:application/octet-stream;base64,' + base64.b64encode(uv).decode()})
        doc['bufferViews'].append({'buffer': 1, 'byteLength': len(uv)})
        doc['accessors'].append({'bufferView': 3, 'componentType': 5126, 'count': 4, 'type': 'VEC2'})
        doc['meshes'][1]['primitives'][0]['attributes']['TEXCOORD_0'] = 3
        image_path = root / (name + '.png')
        image_path.write_bytes(png_alpha(texture))
        doc['images'] = [{'uri': image_path.name}]
        doc['textures'] = [{'source': 0}]
        materials[1]['pbrMetallicRoughness']['baseColorTexture'] = {'index': 0}
    path = root / (name + '.gltf')
    path.write_text(json.dumps(doc), encoding='utf-8')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--no-validation', action='store_true')
    parser.add_argument('--section', choices=['all', 'primary', 'texture', 'legacy', 'shadow', 'guides', 'emitter', 'scene'], default='all')
    parser.add_argument('--scene', type=Path, help='Real glTF scene for --section scene')
    parser.add_argument('--width', type=int, default=320)
    parser.add_argument('--height', type=int, default=180)
    args = parser.parse_args()
    if args.section == 'scene' and (args.scene is None or min(args.width, args.height) < 16):
        parser.error('scene section requires --scene and dimensions >=16')
    repo = Path(__file__).resolve().parents[1]
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    summary = {}
    sys.path.insert(0, str(repo / 'research/stereo_oidn'))
    from stereo_oidn.preprocess import read_exr

    def run(name, scene, renderer, seed=330001, *, frames=1, size=(32,24)):
        dest = root / name
        dest.mkdir()
        width, height = size
        cmd = [str(args.exe.resolve()), '--display=headless', '--devices=0', f'--width={width}', f'--height={height}',
               '--camera-grid=1,1,0,0', '--film=point', '--taa.sequence-length=1', '--denoiser=none',
               '--tonemap=linear', '--exposure=1', '--force-double-sided=on', '--max-ray-depth=4',
               '--sampler=sobol-z3', f'--rng-seed={seed}', '--accumulation=off', '--warmup-frames=0', '--default-value=0',
               f'--frames={frames}', f'--renderer={renderer}', '--samples-per-pixel=1', '--samples-per-pass=1',
               '--filetype=raw', '--format=rgba32', f'--headless={dest / "image"}',
               f'--validation={"off" if args.no_validation else "on"}']
        if renderer == 'restir':
            # Rig's native capture exports effective (WSKP) albedo, not the
            # residual-experts branch's optional true-reflectance capture.
            # Guide fixtures use positive RGB above the demodulation epsilon,
            # so effective and source albedo agree at the checked surface.
            cmd += [f'--restir.capture-directory={dest / "guides"}',
                    '--restir.capture-frames=0', '--restir.canonical-samples=16', '--restir.spatial-samples=2',
                    '--restir.temporal-reuse=on', '--restir.shift-mapping-type=hybrid-shift']
        if renderer == 'raster':
            cmd += ['--ambient=0,0,0', '--pcf=0', '--pcss=0', '--shadow-map-resolution=512',
                    '--shadow-map-radius=4', '--shadow-map-depth=10', '--shadow-map-bias=0.0001']
        cmd.append(str(scene))
        (dest / 'command.json').write_text(json.dumps(cmd, indent=2), encoding='utf-8')
        env = dict(os.environ)
        if not args.no_validation:
            env['VK_LAYER_ENABLES'] = 'VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT'
        with (dest / 'render.log').open('w', encoding='utf-8') as log:
            subprocess.run(cmd, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
        log = (dest / 'render.log').read_text(encoding='utf-8')
        assert not re.search(r'Validation Error|SYNC-HAZARD|VUID-', log), name
        paths = sorted(dest.glob('*.raw'))
        assert len(paths) == frames, (name, paths)
        images = np.stack([np.fromfile(p, '<f4').reshape(height,width,4)[...,:3] for p in paths])
        assert np.isfinite(images).all(), name
        summary[name] = {'center': images[-1,height//2,width//2].tolist(), 'frames': frames}
        (root / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print(name, summary[name], flush=True)
        return images

    cases = [('below', .4, .5, False), ('equal', .5, .5, True), ('above', .6, .5, True),
             ('custom', .6, .7, False), ('zero-equal', 0, 0, True), ('one-equal', 1, 1, True),
             ('over-one', 1, 1.5, False), ('default', .5, None, True)]
    if args.section not in ('all', 'primary'):
        cases = []
    for name, alpha, cutoff, front in cases:
        scene = fixture(root, name, alpha, cutoff)
        expected = [.2,.8,.1] if front else [.8,.1,.2]
        for renderer in ('path-tracer', 'world-normal', 'restir', 'raster'):
            a = run(name + '-' + renderer, scene, renderer)
            expected_value = ([math.sin(.2),0,math.cos(.2)] if front else [0,0,1]) if renderer == 'world-normal' else expected
            np.testing.assert_allclose(a[0,12,16], expected_value, atol=3e-3, rtol=0)
            if renderer == 'path-tracer':
                b = run(name + '-seed2', scene, renderer, 330002)
                np.testing.assert_array_equal(a, b)  # Emission-only fixture, not a noisy beauty test.
    texture_cases = [('texture-pass', 1, 153, .5, True), ('texture-factor-fail', .5, 153, .5, False)]
    for name, factor, tex, cutoff, front in texture_cases if args.section in ('all', 'texture') else []:
        scene = fixture(root, name, factor, cutoff, texture=tex)
        for renderer in ('path-tracer', 'restir'):
            a = run(name + '-' + renderer, scene, renderer)
            np.testing.assert_allclose(a[0,12,16], [.2,.8,.1] if front else [.8,.1,.2], atol=3e-3, rtol=0)

    # Non-MASK behavior must not silently become deterministic MASK behavior.
    for mode in ('BLEND', 'OPAQUE') if args.section in ('all', 'legacy') else ():
        scene = fixture(root, mode, .6, None, mode=mode)
        a = run(mode + '-seed1', scene, 'path-tracer')
        b = run(mode + '-seed2', scene, 'path-tracer', 330002)
        assert np.count_nonzero(a != b) > 30, mode + ': legacy behavior changed'

    for renderer in ('path-tracer', 'restir', 'raster') if args.section in ('all', 'shadow') else ():
        shadows = {}
        for name, alpha in [('hole', 0), ('below', .4), ('solid', 1), ('above', .6)]:
            scene = fixture(root, 'shadow-' + name, alpha, .5, shadow=True)
            shadows[name] = run('shadow-' + renderer + '-' + name, scene, renderer, frames=3 if renderer == 'restir' else 1)
        np.testing.assert_array_equal(shadows['below'], shadows['hole'])
        np.testing.assert_array_equal(shadows['above'], shadows['solid'])
        assert shadows['hole'][-1,12,16].mean() > .05
        assert shadows['solid'][-1,12,16].mean() < shadows['hole'][-1,12,16].mean() * .1
        # A non-default threshold also has to govern shadows, not a global .5.
        scene = fixture(root, 'shadow-custom-' + renderer, .6, .7, shadow=True)
        custom = run('shadow-' + renderer + '-custom', scene, renderer, frames=3 if renderer == 'restir' else 1)
        np.testing.assert_array_equal(custom, shadows['hole'])

    if args.section in ('all', 'guides'):
        for name, alpha, front in [('guide-hole', .4, False), ('guide-solid', .6, True)]:
            scene = fixture(root, name, alpha, .5)
            doc = json.loads(scene.read_text())
            for mat, color in zip(doc['materials'], ([.8,.1,.2], [.2,.8,.1])):
                mat['pbrMetallicRoughness']['baseColorFactor'][:3] = color
                mat['emissiveFactor'] = [0]*3
            scene.write_text(json.dumps(doc), encoding='utf-8')
            for seed in (330001, 330002):
                run(name + str(seed), scene, 'restir', seed)
            for field in ('albedo', 'shading_normal'):
                arrays = [read_exr(root / (name + str(seed)) / 'guides' / field / (field + '000000.exr'), 3) for seed in (330001,330002)]
                np.testing.assert_array_equal(*arrays)
                expected = ([.2,.8,.1] if front else [.8,.1,.2]) if field == 'albedo' else ([math.sin(.2),0,math.cos(.2)] if front else [0,0,1])
                np.testing.assert_allclose(arrays[0][:,12,16], expected, atol=3e-3, rtol=0)
    if args.section in ('all', 'emitter'):
        for renderer in ('path-tracer', 'restir'):
            values = {}
            for name, alpha, cutoff, tex in [('hole', 0, .5, None), ('below', .4, .5, None),
                                            ('solid', 1, .5, None), ('above', .6, .5, None),
                                            ('custom', .6, .7, None), ('texture-hole', 1, .5, 102),
                                            ('texture-solid', 1, .5, 153)]:
                scene = fixture(root, 'emitter-' + renderer + '-' + name, alpha, cutoff, shadow=True, texture=tex)
                doc = json.loads(scene.read_text())
                doc['extensions']['KHR_lights_punctual']['lights'][0]['intensity'] = 0
                doc['materials'][1]['emissiveFactor'] = [1,1,1]
                scene.write_text(json.dumps(doc), encoding='utf-8')
                values[name] = run('emitter-' + renderer + '-' + name, scene, renderer, frames=3 if renderer == 'restir' else 1)
            np.testing.assert_array_equal(values['hole'], values['below'])
            np.testing.assert_array_equal(values['hole'], values['custom'])
            np.testing.assert_array_equal(values['solid'], values['above'])
            np.testing.assert_array_equal(values['hole'], values['texture-hole'])
            np.testing.assert_array_equal(values['solid'], values['texture-solid'])
            # Receiver center does not directly see the offset emitter.
            assert np.max(values['hole'][:,8:16,12:20]) == 0
            assert values['solid'][-1,8:16,12:20].mean() > .001

    if args.section == 'scene':
        size = (args.width, args.height)
        for renderer in ('path-tracer', 'albedo', 'world-normal', 'restir'):
            pair = [run(renderer + str(seed), args.scene.resolve(), renderer, seed, size=size) for seed in (330001,330002)]
            changed = int(np.count_nonzero(np.any(pair[0] != pair[1], axis=-1)))
            summary[renderer + '-changed-pixels'] = changed
            if renderer in ('albedo', 'world-normal'):
                np.testing.assert_array_equal(*pair)
            elif renderer == 'path-tracer':
                assert changed > 0, 'Real scene PT beauty should still have seed-dependent path noise'
        for field in ('albedo', 'shading_normal'):
            pair = [read_exr(root / ('restir' + str(seed)) / 'guides' / field / (field + '000000.exr'), 3) for seed in (330001,330002)]
            np.testing.assert_array_equal(*pair)
            summary['restir-' + field + '-changed-pixels'] = 0
        summary['scope'] = 'Feature-renderer and ReSTIR guides; does not replace server same-pass PT/AOV capture admission.'
        (root / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('Requested MASK GPU regression section passed. Non-MASK behavior remains legacy.', flush=True)


if __name__ == '__main__':
    main()
