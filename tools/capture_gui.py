"""Launch real Phase 5 Dual-Godzilla Tk GUI, advance, optionally save, and capture PNG."""
from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import time
import tkinter as tk
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from social.config import load_config  # noqa: E402
from social.gui import SocialApp  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="demo_social_duo")
    ap.add_argument("--seed", type=int, default=6101)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--lang", default="en", choices=["en", "zh"])
    ap.add_argument("--weights", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save", default=None)
    args = ap.parse_args()

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)

    w = None
    if args.weights:
        data = json.loads(Path(args.weights).read_text(encoding="utf-8"))
        w = data.get("best_weights", data.get("weights"))

    root = tk.Tk()
    app = SocialApp(root, cfg=load_config(), seed=args.seed, weights=w,
                    scenario=args.scenario, lang=args.lang)
    app.running = False
    for _ in range(args.steps):
        app.sim.step()
    app.refresh()
    root.update_idletasks(); root.update()

    if args.save:
        sp = Path(args.save)
        if not sp.is_absolute():
            sp = ROOT / sp
        app.sim.save(sp, include_history=True)

    root.lift(); root.attributes("-topmost", True); root.update()
    time.sleep(0.35); root.update()
    x, y = root.winfo_rootx(), root.winfo_rooty()
    ww, hh = root.winfo_width(), root.winfo_height()
    child = root.winfo_id()
    top = ctypes.windll.user32.GetParent(child) or child
    out_ps = str(out).replace("'", "''")
    ps = r'''
Add-Type -AssemblyName System.Drawing
Add-Type @"
using System;
using System.Runtime.InteropServices;
public class WinCapP5 {
  [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr hwnd, IntPtr hdcBlt, uint nFlags);
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr hwnd, out RECT lpRect);
  public struct RECT { public int Left; public int Top; public int Right; public int Bottom; }
}
"@
$hwnd = [IntPtr]__HWND__
$rect = New-Object WinCapP5+RECT
[WinCapP5]::GetWindowRect($hwnd, [ref]$rect) | Out-Null
$w = $rect.Right - $rect.Left
$h = $rect.Bottom - $rect.Top
if ($w -le 0 -or $h -le 0) { $w = __W__; $h = __H__ }
$bmp = New-Object System.Drawing.Bitmap($w, $h)
$g = [System.Drawing.Graphics]::FromImage($bmp)
$hdc = $g.GetHdc()
$ok = [WinCapP5]::PrintWindow($hwnd, $hdc, 2)
$g.ReleaseHdc($hdc)
if (-not $ok) {
  $g2 = [System.Drawing.Graphics]::FromImage($bmp)
  $g2.CopyFromScreen(__X__, __Y__, 0, 0, $bmp.Size)
  $g2.Dispose()
}
$bmp.Save('__OUT__', [System.Drawing.Imaging.ImageFormat]::Png)
$g.Dispose(); $bmp.Dispose()
Write-Output "$w $h $ok"
'''.replace("__HWND__", str(int(top))).replace("__W__", str(ww)).replace("__H__", str(hh)).replace(
        "__X__", str(x)).replace("__Y__", str(y)).replace("__OUT__", out_ps)
    proc = subprocess.Popen(["powershell", "-NoProfile", "-Command", ps],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 12.0
    while proc.poll() is None and time.time() < deadline:
        try:
            root.update()
        except tk.TclError:
            break
        time.sleep(0.02)
    if proc.poll() is None:
        proc.kill()
    s = app.sim.summary()
    print(f"captured {out} step={app.sim.time} synergy={s['synergy_fraction']:.3f} "
          f"calls={s['pair_calls_emitted']} closure={s['closure_ok']}")
    app.close()
    sys.exit(0)


if __name__ == "__main__":
    main()
