"""Measure Stereo-EpiNAFNet CUDA FP16 inference and online capture geometry."""

import argparse
from collections import deque
from contextlib import contextmanager
import csv
import ctypes
import json
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import threading
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "stereo_oidn"))
from stereo_oidn.epinaf_model import build_epinaf_model
from stereo_oidn.epipolar_geometry import epipolar_geometry_from_ndc_capture


REFERENCES = [
    ("SCF H8 (recorded)", 21.66, 18.02),
    ("SCF H4 (recorded)", 22.57, 18.78),
    ("RT Balanced (recorded)", 15.74, 14.03),
]
STAGES = ("stem+enc", "GECA", "dec", "affinity")


def select_gpu(index):
    output = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,name,pci.bus_id", "--format=csv,noheader",
    ], text=True)
    for i, uuid, name, bus in csv.reader(output.splitlines(), skipinitialspace=True):
        if (index is None and "RTX 4090" in name) or int(i) == index:
            os.environ["CUDA_VISIBLE_DEVICES"] = uuid
            return uuid, name, bus
    raise RuntimeError("No requested NVIDIA GPU found")


def wddm_adapter_id(bus):
    """Identify the same adapter in the Windows GPU Engine counters."""
    cuda = ctypes.WinDLL("nvcuda.dll")
    device = ctypes.c_int()
    luid = ctypes.create_string_buffer(8)
    nodes = ctypes.c_uint()
    # NVSMI prints an eight-digit PCI domain, CUDA expects four digits.
    domain, address = bus.split(":", 1)
    pci_address = f"{int(domain, 16):04x}:{address}".encode("ascii")
    if (
        cuda.cuInit(0)
        or cuda.cuDeviceGetByPCIBusId(ctypes.byref(device), pci_address)
        or cuda.cuDeviceGetLuid(luid, ctypes.byref(nodes), device)
    ):
        raise RuntimeError(f"Cannot map CUDA device {bus} to Windows GPU Engine counters")
    low, high = struct.unpack("<II", luid.raw)
    return f"0x{high:08x}_0x{low:08x}"


class Telemetry:
    """Track device utilization and WDDM engine usage independently of the timer."""

    def __init__(self, uuid, adapter):
        self.gpu = deque(maxlen=1000)
        self.engines = deque(maxlen=500)
        self.adapter = adapter
        self.children = []
        self.threads = []
        self.windows = sys.platform == "win32"
        self._start([
            "nvidia-smi", "-i", uuid,
            "--query-gpu=utilization.gpu,utilization.encoder,utilization.decoder",
            "--format=csv,noheader,nounits", "--loop-ms=250",
        ], self._read_gpu)
        if self.windows:
            # WDDM nvidia-smi omits GPU graphics usage per PID. The engine
            # counters include both graphics and video engines.
            script = r"""
$ErrorActionPreference = 'Stop'
Get-Counter '\GPU Engine(*)\Utilization Percentage' -Continuous | ForEach-Object {
    $processes = @{}
    $rows = @(foreach ($counter in $_.CounterSamples) {
        if ($counter.CookedValue -le 0) { continue }
        if ($counter.InstanceName -match '^pid_(\d+)_luid_(.+?)_phys_(\d+)_eng_(\d+)_engtype_(.+)$') {
            $id = [int]$Matches[1]
            $adapter = $Matches[2] + '/' + $Matches[3]
            $engine = $Matches[4] + '/' + $Matches[5]
            if (!$processes.ContainsKey($id)) {
                $processes[$id] = (Get-Process -Id $id -ErrorAction SilentlyContinue).ProcessName
            }
            @($id, $processes[$id], $adapter, $engine, [math]::Round($counter.CookedValue, 3)) | ConvertTo-Json -Compress
        }
    })
    '[' + ($rows -join ',') + ']'
}
"""
            self._start(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script], self._read_engines)

    def _start(self, command, consume):
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
            creationflags=subprocess.CREATE_NO_WINDOW if self.windows else 0,
        )
        self.children.append(process)

        def read():
            for line in process.stdout:
                consume(time.monotonic(), line.strip())

        thread = threading.Thread(target=read, daemon=True)
        thread.start()
        self.threads.append(thread)

    def _read_gpu(self, timestamp, line):
        try:
            load, enc, dec = (int(value) if value.strip().isdigit() else None for value in line.split(","))
        except ValueError:
            return
        if load is not None:
            self.gpu.append((timestamp, load, enc, dec))

    def _read_engines(self, timestamp, line):
        if line.startswith("["):
            self.engines.append((timestamp, json.loads(line)))

    def close(self):
        for process in self.children:
            process.terminate()
        for process in self.children:
            process.wait()
        for thread in self.threads:
            thread.join()

    def quiet_baseline(self, timeout):
        print("Waiting for three consecutive target GPU samples below 5%...", flush=True)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            now = time.monotonic()
            recent = [entry for entry in list(self.gpu) if now - entry[0] < 2]
            engine_samples = [entry for entry in list(self.engines) if now - entry[0] < 4]
            if len(recent) >= 3 and all(entry[1] < 5 for entry in recent[-3:]):
                if not self.windows or len(engine_samples) >= 2:
                    return self.summary(recent[-3:], engine_samples, "preflight")
            time.sleep(.1)
        recent = list(self.gpu)[-5:]
        raise RuntimeError(f"GPU preflight timed out (load/encode/decode: {[entry[1:] for entry in recent]}, "
                           f"process samples: {len(self.engines)})")

    def round_summary(self, start, end, label):
        # Each WDDM value covers the preceding counter interval. Wait until
        # an interval covering the end of this round reaches the reader.
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if self.gpu and self.gpu[-1][0] >= end and (
                not self.windows or (self.engines and self.engines[-1][0] >= end)
            ):
                break
            time.sleep(.05)
        else:
            raise RuntimeError("GPU telemetry did not cover the timed round")

        def covering(entries):
            after = [item for item in list(entries) if item[0] >= start]
            return [item for item in after if item[0] < end] + next(
                ([item] for item in after if item[0] >= end), [],
            )

        return self.summary(covering(self.gpu), covering(self.engines), label)

    def summary(self, gpu, engine_samples, label):
        peaks = {}
        remote = {}
        for _, rows in engine_samples:
            for pid, name, adapter, engine, usage in rows:
                if self.adapter is not None and adapter.split("/", 1)[0] != self.adapter:
                    continue
                if pid == os.getpid():
                    continue
                key = f"{name or 'PID'}({pid},{engine.split('/', 1)[-1]})"
                peaks[key] = max(peaks.get(key, 0.), usage)
                if re.search(r"gameviewer|^uu|^uuremote", name or "", re.IGNORECASE):
                    remote[key] = max(remote.get(key, 0.), usage)
        top = sorted(peaks.items(), key=lambda entry: -entry[1])[:5]
        device = [entry[1:] for entry in gpu]
        print(f"{label} GPU/enc/dec={device} | foreign engines={top} | UU/GameViewer={remote}", flush=True)
        return peaks


def scene(height, width, channels_last):
    generator = torch.Generator(device="cuda").manual_seed(412)
    raw = torch.rand((2, 9, height, width), device="cuda", dtype=torch.float16, generator=generator)
    if channels_last:
        raw = raw.contiguous(memory_format=torch.channels_last)
    near, far = 0.1, 100.0
    projection = torch.tensor([
        [1.17, 0., 0., 0.], [0., 1.10, 0., 0.],
        [0., 0., -far / (far - near), -near * far / (far - near)], [0., 0., -1., 0.],
    ])
    inverse = torch.linalg.inv(projection)
    cameras = {}
    for eye, x in (("left", -.032), ("right", .032)):
        pose = torch.eye(4)
        pose[0, 3] = x
        cameras[eye] = {
            name: matrix.T.flatten().tolist()
            for name, matrix in (("projection", projection), ("inverse_projection", inverse), ("inverse_view", pose))
        }
    depth = torch.full((1, 2, 1, height, width), -projection[2, 2].item() + projection[2, 3].item() / 2., device="cuda")
    depth[..., :height // 20, :] = 1.
    return raw.unflatten(0, (1, 2)), depth, cameras


@contextmanager
def stage_events(model):
    groups = {
        "stem+enc": [model.unshuffle, model.stem, *model.encoders, *model.downsamplers],
        "GECA": [*model.encoder_attention.values(), *model.decoder_attention.values()],
        "dec": [*model.upsamplers, *model.decoders],
        "affinity": [model.affinity_head],
    }
    events = {stage: [] for stage in groups}
    hooks = []

    def attach(module, stage):
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        events[stage].append((begin, end))
        hooks.append(module.register_forward_pre_hook(lambda *_: begin.record()))
        hooks.append(module.register_forward_hook(lambda *_: end.record()))

    try:
        for stage, modules in groups.items():
            for module in modules:
                attach(module, stage)
        yield events
    finally:
        for hook in hooks:
            hook.remove()


def measure_round(model, raw, depth, cameras, samples):
    events = [tuple(torch.cuda.Event(enable_timing=True) for _ in range(3)) for _ in range(samples)]
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    dir_scales = model.attention_scales
    for begin, projected, end in events:
        begin.record()
        geometry = epipolar_geometry_from_ndc_capture(depth, cameras, epipolar_dir_scales=dir_scales)
        projected.record()
        result = model(raw, geometry)
        end.record()
        del result, geometry
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 2**20
    # Collect stage timings separately so Python hook overhead is absent from
    # the measured full forwards. Unattributed work includes normals and skips.
    geometry = epipolar_geometry_from_ndc_capture(depth, cameras, epipolar_dir_scales=dir_scales)
    with stage_events(model) as stages:
        result = model(raw, geometry)
    torch.cuda.synchronize()
    end = time.monotonic()
    if not torch.isfinite(result).all().item():
        raise RuntimeError("benchmark forward returned non-finite output")
    values = [(a.elapsed_time(b), b.elapsed_time(c), a.elapsed_time(c)) for a, b, c in events]
    breakdown = [sum(a.elapsed_time(b) for a, b in stages[name]) for name in STAGES]
    return start, end, values, breakdown, peak


def compare(args, monitor, baseline):
    layouts = [False, True] if args.channels_last else [False]
    rows = []
    for channel_last in layouts:
        raw, depth, cameras = scene(args.height, args.width, channel_last)
        for preset in ("balanced", "fast"):
            label = preset + (" channels_last" if channel_last else "")
            model = build_epinaf_model(preset, seed=7).cuda().eval()
            if channel_last:
                model.to(memory_format=torch.channels_last)
            parameters = sum(p.numel() for p in model.parameters())
            print(f"{label}: warming up with online geometry", flush=True)
            for _ in range(3):
                model(raw, epipolar_geometry_from_ndc_capture(depth, cameras, epipolar_dir_scales=model.attention_scales))
            torch.cuda.synchronize()
            timings, breakdowns, peaks = [], [], []
            attempts = 0
            while len(breakdowns) < args.rounds:
                attempts += 1
                if attempts > args.rounds + 10:
                    raise RuntimeError(f"Persistent GPU interference while measuring {label}")
                start, end, values, stages, peak = measure_round(model, raw, depth, cameras, args.samples)
                foreign = monitor.round_summary(start, end, f"{label} round {attempts}")
                affected = {
                    name: usage for name, usage in foreign.items()
                    if usage >= baseline.get(name, 0.) + 5
                }
                if affected:
                    print(f"Retaking {label} round {attempts}; foreign engine spikes {affected}", flush=True)
                    continue
                timings.extend(values)
                breakdowns.append(stages)
                peaks.append(peak)
            geometry, forward, total = map(statistics.median, zip(*timings))
            print(f"{label} accepted samples (geometry, forward, total CUDA ms) "
                  f"{[[round(v, 3) for v in sample] for sample in timings]}", flush=True)
            rows.append((label, parameters, max(peaks), geometry, forward, total, *map(statistics.median, zip(*breakdowns))))
            del model
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-index", type=int, help="nvidia-smi index (default: first RTX 4090)")
    parser.add_argument("--height", type=int, default=1760)
    parser.add_argument("--width", type=int, default=1680)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--samples", type=int, default=3, help="online geometry/forward samples per round")
    parser.add_argument("--idle-timeout", type=float, default=120)
    parser.add_argument("--channels-last", action="store_true", help="also measure a channels-last input/model")
    args = parser.parse_args()
    if min(args.rounds, args.samples, args.idle_timeout) <= 0:
        parser.error("rounds, samples and idle timeout must be positive")
    if min(args.width, args.height) < 16 or args.width % 16 or args.height % 16:
        parser.error("height and width must be positive multiples of 16")
    uuid, name, bus = select_gpu(args.gpu_index)
    adapter = wddm_adapter_id(bus) if sys.platform == "win32" else None
    print(f"{name} [{uuid}], {args.width}x{args.height}/eye, FP16 AMP, "
          f"{args.rounds} rounds x {args.samples} samples", flush=True)
    if adapter is not None:
        print(f"WDDM target adapter {adapter}", flush=True)
    monitor = Telemetry(uuid, adapter)
    try:
        baseline = monitor.quiet_baseline(args.idle_timeout)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            rows = compare(args, monitor, baseline)
    finally:
        monitor.close()
    print("\nCUDA event medians in ms; peak PyTorch allocated VRAM in MiB (online geometry + forward)")
    print(f"{'model':25} {'parameters':>10} {'VRAM MiB':>9} {'geo':>9} {'forward':>9} {'total':>9}"
          + "".join(f" {stage:>9}" for stage in STAGES))
    for label, params, peak, *millis in rows:
        print(f"{label:25} {params:10,d} {peak:9.2f}" + "".join(f" {value:9.3f}" for value in millis))
    for label, total, forward in REFERENCES:
        print(f"{label:25} {'-':>10} {'-':>9} {'-':>9} {forward:9.3f} {total:9.3f}")


if __name__ == "__main__":
    main()
