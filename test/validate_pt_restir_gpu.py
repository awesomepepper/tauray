"""Generate small glTF fixtures and validate PT/ReSTIR numerical boundaries."""

import argparse
import array
import json
import math
import pathlib
import re
import shutil
import struct
import subprocess


VALIDATION_ERROR = re.compile(
    r"(?:Validation Error|VUID-[A-Za-z0-9_-]+)", re.IGNORECASE
)


class BufferBuilder:
    def __init__(self):
        self.data = bytearray()
        self.views = []

    def add(self, payload, target=None):
        while len(self.data) % 4:
            self.data.append(0)
        view = {
            "buffer": 0,
            "byteOffset": len(self.data),
            "byteLength": len(payload),
        }
        if target is not None:
            view["target"] = target
        self.views.append(view)
        self.data.extend(payload)
        return len(self.views) - 1


def add_plane(builder, accessors, zero_normals=False, degenerate=False):
    if degenerate:
        positions = (-0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4, 0.0, 0.0)
        normals = (0.0,) * 9
        uvs = (0.0, 0.0, 0.5, 0.0, 1.0, 0.0)
        indices = (0, 1, 2)
        count = 3
        minimum = [-0.4, 0.0, 0.0]
        maximum = [0.4, 0.0, 0.0]
    else:
        positions = (
            -1.0, -1.0, 0.0,
             1.0, -1.0, 0.0,
             1.0,  1.0, 0.0,
            -1.0,  1.0, 0.0,
        )
        normal = 0.0 if zero_normals else 1.0
        normals = tuple(value for _ in range(4) for value in (0.0, 0.0, normal))
        uvs = (0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0)
        indices = (0, 1, 2, 0, 2, 3)
        count = 4
        minimum = [-1.0, -1.0, 0.0]
        maximum = [1.0, 1.0, 0.0]

    position_view = builder.add(struct.pack(f"<{len(positions)}f", *positions), 34962)
    normal_view = builder.add(struct.pack(f"<{len(normals)}f", *normals), 34962)
    uv_view = builder.add(struct.pack(f"<{len(uvs)}f", *uvs), 34962)
    index_view = builder.add(struct.pack(f"<{len(indices)}H", *indices), 34963)
    first = len(accessors)
    accessors.extend([
        {
            "bufferView": position_view,
            "componentType": 5126,
            "count": count,
            "type": "VEC3",
            "min": minimum,
            "max": maximum,
        },
        {
            "bufferView": normal_view,
            "componentType": 5126,
            "count": count,
            "type": "VEC3",
        },
        {
            "bufferView": uv_view,
            "componentType": 5126,
            "count": count,
            "type": "VEC2",
        },
        {
            "bufferView": index_view,
            "componentType": 5123,
            "count": len(indices),
            "type": "SCALAR",
        },
    ])
    return {
        "attributes": {
            "POSITION": first,
            "NORMAL": first + 1,
            "TEXCOORD_0": first + 2,
        },
        "indices": first + 3,
    }


def write_glb(path, kind):
    builder = BufferBuilder()
    accessors = []
    meshes = []
    materials = []
    nodes = [{"name": "Camera", "camera": 0}]
    extensions_used = []
    top_extensions = {}

    if kind == "empty":
        # Keep one valid but off-camera primitive so the renderer exercises a
        # real scene/TLAS while every camera ray still reaches the background.
        hidden_primitive = add_plane(builder, accessors)
        materials.append({
            "name": "Off-camera geometry",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.0, 0.0, 0.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
            "doubleSided": True,
        })
        hidden_primitive["material"] = 0
        meshes.append({"primitives": [hidden_primitive]})
        nodes.append({
            "name": "Off-camera geometry",
            "mesh": 0,
            "translation": [100.0, 100.0, -4.0],
        })
    else:
        background_primitive = add_plane(builder, accessors)
        materials.append({
            "name": "Emissive reference",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.0, 0.0, 0.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
            "emissiveFactor": [2.0, 1.0, 0.4],
            "doubleSided": True,
        })
        background_primitive["material"] = 0
        meshes.append({"primitives": [background_primitive]})
        nodes.append({
            "name": "Emissive background",
            "mesh": 0,
            "translation": [0.0, 0.0, -4.0],
            "scale": [2.5, 2.5, 1.0],
        })

    if kind == "transmission":
        extensions_used = ["KHR_materials_transmission", "KHR_materials_ior"]
        glass_primitive = add_plane(builder, accessors)
        materials.append({
            "name": "Equal IOR transmission",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.0,
            },
            "extensions": {
                "KHR_materials_transmission": {"transmissionFactor": 1.0},
                "KHR_materials_ior": {"ior": 1.0},
            },
            "doubleSided": True,
        })
        glass_primitive["material"] = 1
        meshes.append({"primitives": [glass_primitive]})
        nodes.append({
            "name": "Equal IOR pane",
            "mesh": 1,
            "translation": [0.0, 0.0, -2.0],
            "scale": [0.85, 0.85, 1.0],
        })
    elif kind == "robustness":
        extensions_used = ["KHR_lights_punctual", "TR_data"]
        top_extensions = {
            "KHR_lights_punctual": {
                "lights": [{
                    "name": "Mutation light",
                    "type": "point",
                    "color": [1.0, 0.8, 0.5],
                    "intensity": 50.0,
                }]
            }
        }
        mirror_primitive = add_plane(builder, accessors)
        zero_normal_primitive = add_plane(builder, accessors, zero_normals=True)
        degenerate_primitive = add_plane(builder, accessors, degenerate=True)
        materials.extend([
            {
                "name": "Perfect mirror",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.9, 0.9, 0.9, 1.0],
                    "metallicFactor": 1.0,
                    "roughnessFactor": 0.0,
                },
                "doubleSided": True,
            },
            {
                "name": "Degenerate geometry material",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.2, 0.8, 0.3, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.4,
                },
                "doubleSided": True,
            },
        ])
        mirror_primitive["material"] = 1
        zero_normal_primitive["material"] = 2
        degenerate_primitive["material"] = 2
        meshes.extend([
            {"primitives": [mirror_primitive]},
            {"primitives": [zero_normal_primitive]},
            {"primitives": [degenerate_primitive]},
        ])
        nodes.extend([
            {
                "name": "Mirror",
                "mesh": 1,
                "translation": [-0.55, 0.0, -2.0],
                "scale": [0.45, 0.75, 1.0],
            },
            {
                "name": "Zero normal surface",
                "mesh": 2,
                "translation": [0.55, 0.0, -2.2],
                "scale": [0.45, 0.75, 1.0],
            },
            {
                "name": "Zero-area triangle",
                "mesh": 3,
                "translation": [0.0, 0.65, -1.8],
            },
            {
                "name": "Mutation point light",
                "translation": [0.0, 1.0, -1.0],
                "extensions": {
                    "KHR_lights_punctual": {"light": 0},
                    "TR_data": {"light": {"radius": 0.1, "angle": 0.0}},
                },
            },
        ])

    scene = {
        "asset": {"version": "2.0", "generator": "Tauray PT/ReSTIR tests"},
        "cameras": [{
            "type": "perspective",
            "perspective": {
                "yfov": 0.8,
                "aspectRatio": 1.0,
                "znear": 0.1,
                "zfar": 100.0,
            },
        }],
        "nodes": nodes,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "scene": 0,
    }
    if extensions_used:
        scene["extensionsUsed"] = extensions_used
    if top_extensions:
        scene["extensions"] = top_extensions
    if meshes:
        scene["meshes"] = meshes
        scene["materials"] = materials
        scene["buffers"] = [{"byteLength": len(builder.data)}]
        scene["bufferViews"] = builder.views
        scene["accessors"] = accessors

    if path.suffix.lower() == ".gltf":
        if builder.data:
            binary_path = path.with_suffix(".bin")
            scene["buffers"][0]["uri"] = binary_path.name
            binary_path.write_bytes(bytes(builder.data))
        path.write_text(
            json.dumps(scene, separators=(",", ":")), encoding="utf-8"
        )
        return

    json_chunk = json.dumps(scene, separators=(",", ":")).encode("utf-8")
    json_chunk += b" " * ((-len(json_chunk)) % 4)
    if builder.data:
        binary = bytes(builder.data)
        binary += b"\0" * ((-len(binary)) % 4)
        total = 28 + len(json_chunk) + len(binary)
        payload = (
            struct.pack("<4sII", b"glTF", 2, total)
            + struct.pack("<II", len(json_chunk), 0x4E4F534A)
            + json_chunk
            + struct.pack("<II", len(binary), 0x004E4942)
            + binary
        )
    else:
        total = 20 + len(json_chunk)
        payload = (
            struct.pack("<4sII", b"glTF", 2, total)
            + struct.pack("<II", len(json_chunk), 0x4E4F534A)
            + json_chunk
        )
    path.write_bytes(payload)


def read_raw(prefix, frame, width, height):
    path = pathlib.Path(f"{prefix}{frame}.raw")
    expected = width * height * 4
    if not path.is_file() or path.stat().st_size != expected * 4:
        raise RuntimeError(f"invalid RAW output {path}")
    values = array.array("f")
    values.frombytes(path.read_bytes())
    for index, value in enumerate(values):
        if not math.isfinite(value):
            raise RuntimeError(f"{path} has non-finite value at {index}")
    return values


def run_render(executable, scene, prefix, renderer, transparent, width, height):
    command = [
        str(executable),
        f"--renderer={renderer}",
        "--display=headless",
        "--devices=0",
        f"--width={width}",
        f"--height={height}",
        "--frames=2",
        "--validation=on",
        "--rng-seed=17",
        "--accumulation=off",
        "--denoiser=none",
        "--max-ray-depth=3",
        "--samples-per-pixel=1",
        "--samples-per-pass=1",
        "--film=box",
        "--film-radius=0.5",
        "--tonemap=linear",
        "--filetype=raw",
        "--transparent-background=" + ("on" if transparent else "off"),
        "--headless=" + str(prefix),
        str(scene),
    ]
    result = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", check=False,
    )
    (prefix.parent / f"{prefix.name}tauray.log").write_text(
        result.stdout, encoding="utf-8"
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"{renderer} failed for {scene.name}:\n{result.stdout}"
        )
    match = VALIDATION_ERROR.search(result.stdout)
    if match:
        raise RuntimeError(
            f"Vulkan validation failed for {renderer}/{scene.name}: "
            f"{match.group(0)}"
        )
    return [read_raw(prefix, frame, width, height) for frame in range(2)]


def run_mutation(executable, scene, prefix, accumulation, width, height):
    result = subprocess.run(
        [
            str(executable), str(scene), str(prefix),
            "on" if accumulation else "off",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", check=False,
    )
    (prefix.parent / f"{prefix.name}tauray.log").write_text(
        result.stdout, encoding="utf-8"
    )
    if result.returncode != 0 or VALIDATION_ERROR.search(result.stdout):
        raise RuntimeError(
            "ReSTIR mutation run failed (accumulation={}):\n{}".format(
                accumulation, result.stdout
            )
        )
    for marker in (
        "kind=material frame=2",
        "kind=light frame=3",
        "kind=animation-transform frame=4",
    ):
        if marker not in result.stdout:
            raise RuntimeError(f"mutation run omitted marker {marker}")
    return [read_raw(prefix, frame, width, height) for frame in range(5)]


def require_restir_depth_rejected(executable, scene, depth):
    result = subprocess.run(
        [
            str(executable), "--renderer=restir", "--display=headless",
            "--devices=0", "--width=16", "--height=16", "--frames=1",
            "--filetype=none", f"--max-ray-depth={depth}", str(scene),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", check=False,
    )
    if result.returncode == 0 or "ReSTIR" not in result.stdout:
        raise RuntimeError(
            f"ReSTIR depth {depth} was not rejected at renderer creation"
        )


def require_visible(images, label):
    if max(abs(images[-1][i]) for i in range(0, len(images[-1]), 4)) <= 1e-5 and \
       max(abs(images[-1][i]) for i in range(1, len(images[-1]), 4)) <= 1e-5 and \
       max(abs(images[-1][i]) for i in range(2, len(images[-1]), 4)) <= 1e-5:
        raise RuntimeError(f"{label} has no visible RGB output")


def require_nonconstant(images, label):
    pixels = images[-1]
    rgb = [pixels[i] for i in range(len(pixels)) if i % 4 != 3]
    if max(rgb) - min(rgb) < 1e-4:
        raise RuntimeError(f"{label} is effectively constant")


def require_alpha(images, expected, label):
    for frame, pixels in enumerate(images):
        if any(abs(pixels[i] - expected) > 1e-6 for i in range(3, len(pixels), 4)):
            raise RuntimeError(
                f"{label} frame {frame} alpha is not uniformly {expected}"
            )


def require_deterministic(first, second, label):
    for frame, (left, right) in enumerate(zip(first, second)):
        if left.tobytes() != right.tobytes():
            raise RuntimeError(f"{label} frame {frame} is not bitwise repeatable")


def require_transmission_match(transmission, reference, label):
    pixels = transmission[-1]
    baseline = reference[-1]
    active = 0
    matching = 0
    for pixel in range(len(pixels) // 4):
        offset = pixel * 4
        if max(abs(baseline[offset + c]) for c in range(3)) <= 1e-5:
            continue
        active += 1
        if all(
            abs(pixels[offset + c] - baseline[offset + c]) <= 1e-4
            for c in range(3)
        ):
            matching += 1
    if active == 0 or matching / active < 0.95:
        raise RuntimeError(
            f"{label} equal-IOR match is {matching}/{active}; expected >=95%"
        )
    print(f"{label}: equal-IOR active match {matching}/{active} ({matching/active:.4%})")


def require_close(actual, expected, label, tolerance=1e-3):
    # The renderer resolves through an FP16 color target before writing the
    # RGBA32F test file. Around values near two, one FP16 ULP is ~0.00195.
    worst = 0.0
    for left, right in zip(actual, expected):
        error = abs(left - right)
        worst = max(worst, error)
        if error > tolerance * max(1.0, abs(left), abs(right)):
            raise RuntimeError(
                f"{label} differs by {error} (worst={worst})"
            )


def require_accumulation_and_invalidation(enabled, disabled):
    require_close(enabled[0], disabled[0], "ReSTIR accumulation frame 0")
    if not any(
        abs(disabled[0][i] - disabled[1][i]) > 1e-5
        for i in range(0, len(disabled[0]), 4)
    ):
        raise RuntimeError("ReSTIR fixture did not produce distinct samples")
    mean = array.array(
        "f", ((left + right) * 0.5 for left, right in zip(disabled[0], disabled[1]))
    )
    require_close(enabled[1], mean, "ReSTIR two-frame accumulation")
    for frame, mutation in (
        (2, "material"), (3, "light"), (4, "animation-transform")
    ):
        require_close(
            enabled[frame], disabled[frame],
            f"ReSTIR {mutation} accumulation invalidation"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", required=True, type=pathlib.Path)
    parser.add_argument(
        "--mutation-executable", required=True, type=pathlib.Path
    )
    parser.add_argument("--output-directory", required=True, type=pathlib.Path)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--height", type=int, default=64)
    args = parser.parse_args()
    if args.width <= 0 or args.height <= 0:
        parser.error("dimensions must be positive")

    root = args.output_directory.resolve()
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    scenes = {}
    for kind in ("empty", "reference", "transmission", "robustness"):
        scenes[kind] = root / f"{kind}.glb"
        write_glb(scenes[kind], kind)
    scenes["reference_ascii"] = root / "ascii" / "reference.gltf"
    scenes["reference_ascii"].parent.mkdir()
    write_glb(scenes["reference_ascii"], "reference")

    require_restir_depth_rejected(args.executable, scenes["reference"], 1)
    require_restir_depth_rejected(args.executable, scenes["reference"], 65)

    for renderer in ("path-tracer", "restir"):
        outputs = {}
        for kind in scenes:
            first_prefix = root / f"{renderer}_{kind}_a_"
            second_prefix = root / f"{renderer}_{kind}_b_"
            first = run_render(
                args.executable, scenes[kind], first_prefix, renderer,
                kind == "empty", args.width, args.height,
            )
            second = run_render(
                args.executable, scenes[kind], second_prefix, renderer,
                kind == "empty", args.width, args.height,
            )
            require_deterministic(first, second, f"{renderer}/{kind}")
            if kind == "empty":
                require_alpha(first, 0.0, f"{renderer}/transparent background")
            else:
                require_visible(first, f"{renderer}/{kind}")
            if kind == "robustness":
                require_nonconstant(first, f"{renderer}/{kind}")
            outputs[kind] = first
        require_transmission_match(
            outputs["transmission"], outputs["reference"], renderer
        )

    accumulation_enabled = run_mutation(
        args.mutation_executable, scenes["robustness"],
        root / "restir_mutation_accumulated_", True, args.width, args.height,
    )
    accumulation_disabled = run_mutation(
        args.mutation_executable, scenes["robustness"],
        root / "restir_mutation_unaccumulated_", False,
        args.width, args.height,
    )
    require_accumulation_and_invalidation(
        accumulation_enabled, accumulation_disabled
    )


if __name__ == "__main__":
    main()
