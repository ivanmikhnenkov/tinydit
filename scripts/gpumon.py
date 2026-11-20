"""GPU and host monitor for a training run: appends to <run dir>/gpu.jsonl about once a second one line per GPU and
one host line (keys in notes/RUNFILES.md). Reads nvidia-smi only, so it needs nothing beyond the driver.

    python scripts/gpumon.py out/runs/<run> &          # stops on SIGTERM / SIGINT

GPU: utilisation, memory, power draw and the enforced limit, temperature, SM clock, active throttle reasons, PCIe
link generation and width, and PCIe traffic (from `nvidia-smi dmon -s t`, null where the GPU does not report it).
Host: 1-minute load, RAM used and page cache, read rate summed over the physical disks.
"""
from __future__ import annotations
import json, os, signal, subprocess, sys, threading, time

FIELDS = {   # contract key: nvidia-smi field names, first one this driver accepts wins
    "gpu": ["index"], "util": ["utilization.gpu"], "mem": ["memory.used"], "mem_total": ["memory.total"],
    "power": ["power.draw.instant", "power.draw"], "power_limit": ["enforced.power.limit", "power.limit"],
    "temp": ["temperature.gpu"], "clock": ["clocks.sm"],
    "throttle": ["clocks_event_reasons.active", "clocks_throttle_reasons.active"],
    "pcie_gen": ["pcie.link.gen.gpucurrent", "pcie.link.gen.current"], "pcie_width": ["pcie.link.width.current"],
}
REASONS = {0x1: "idle", 0x2: "app_clocks", 0x4: "sw_power_cap", 0x8: "hw_slowdown", 0x10: "sync_boost",
           0x20: "sw_thermal", 0x40: "hw_thermal", 0x80: "hw_power_brake", 0x100: "display_clocks"}


CVD = os.environ.get("CUDA_VISIBLE_DEVICES", "")   # the run's GPUs when it names them by index, else every GPU
SEL = ["-i", CVD] if CVD and all(x.strip().isdigit() for x in CVD.split(",")) else []


def valid(field):
    r = subprocess.run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader", "-i", "0"], capture_output=True, text=True)
    return r.returncode == 0 and "Field" not in r.stdout


def number(s):
    try: return float(s)
    except ValueError: return None                                   # [N/A], [Not Supported]


def throttle(s):
    try: m = int(s, 16)
    except ValueError: return ""
    return ",".join(n for bit, n in REASONS.items() if m & bit)


class PCIe:
    """Latest rx/tx MB/s per GPU from a `nvidia-smi dmon -s t` stream."""
    def __init__(self):
        self.v, self.p = {}, None
        try: self.p = subprocess.Popen(["nvidia-smi", "dmon", "-s", "t", "-d", "1", *SEL], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError: return
        threading.Thread(target=self._read, daemon=True).start()
    def _read(self):
        for line in self.p.stdout:
            x = line.split()
            if len(x) >= 3 and not line.startswith("#"):
                self.v[int(x[0])] = (number(x[1]), number(x[2]))
    def get(self, i):
        return self.v.get(i, (None, None))


class Host:
    def __init__(self):
        self.disks = [d for d in os.listdir("/sys/block") if not d.startswith(("loop", "ram", "zram"))
                      and not os.listdir(f"/sys/block/{d}/slaves")]   # physical disks: md/dm devices sit on top of them
        self.last = None
    def _sectors(self):
        n = 0
        for line in open("/proc/diskstats"):
            x = line.split()
            if x[2] in self.disks: n += int(x[5])
        return n
    def line(self, t):
        mi = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
        s = self._sectors(); rate = None
        if self.last: rate = round((s - self.last[1]) * 512 / 2**20 / max(t - self.last[0], 1e-3), 1)
        self.last = (t, s)
        return {"load1": os.getloadavg()[0], "cpus": os.cpu_count(), "ram_used_gb": round((mi["MemTotal"] - mi["MemAvailable"]) / 2**20, 2),
                "ram_total_gb": round(mi["MemTotal"] / 2**20, 2), "page_cache_gb": round(mi["Cached"] / 2**20, 2), "disk_read_mb_s": rate}


def main():
    run = sys.argv[1]; os.makedirs(run, exist_ok=True)
    keys, names = [], []
    for k, cands in FIELDS.items():
        f = next((c for c in cands if valid(c)), None)
        if f: keys.append(k); names.append(f)
    smi = subprocess.Popen(["nvidia-smi", f"--query-gpu={','.join(names)}", "--format=csv,noheader,nounits", "-lms", "1000", *SEL],
                           stdout=subprocess.PIPE, text=True)
    pcie, host = PCIe(), Host()
    def stop(*_):
        for p in (smi, pcie.p):
            if p: p.terminate()
        sys.exit(0)
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    with open(os.path.join(run, "gpu.jsonl"), "a") as f:
        for line in smi.stdout:
            v = dict(zip(keys, (x.strip() for x in line.split(","))))
            t = round(time.time(), 1); g = int(v["gpu"])
            rec = {"t": t, "gpu": g, **{k: number(x) for k, x in v.items() if k not in ("gpu", "throttle")}}
            rec["throttle"] = throttle(v.get("throttle", ""))
            rec["pcie_rx"], rec["pcie_tx"] = pcie.get(g)
            if g == 0: f.write(json.dumps({"t": t, "host": host.line(t)}) + "\n")
            f.write(json.dumps(rec) + "\n"); f.flush()


if __name__ == "__main__":
    main()
