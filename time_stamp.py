# -*- coding: utf-8 -*-
"""
Created on Fri Mar 27 12:32:07 2026

@author: 16626
"""

import os
import re
import glob
import bisect
import numpy as np

def extract_timestamp(filepath):
    fname = os.path.basename(filepath)
    m = re.search(r'_(\d+)\.png$', fname)
    if not m:
        raise ValueError(f"Could not extract timestamp from filename: {fname}")
    return int(m.group(1))

def find_nearest_radar_index(t_ts, radar_timestamps):
    pos = bisect.bisect_left(radar_timestamps, t_ts)

    if pos == 0:
        return 0
    if pos == len(radar_timestamps):
        return len(radar_timestamps) - 1

    before = radar_timestamps[pos - 1]
    after = radar_timestamps[pos]

    if abs(t_ts - before) <= abs(after - t_ts):
        return pos - 1
    return pos

def analyze_time_diffs(thermal_root, radar_root, use_every_third_thermal=True):
    class_names = sorted([
        d for d in os.listdir(thermal_root)
        if os.path.isdir(os.path.join(thermal_root, d))
    ])

    all_dts = []

    for c in class_names:
        t_dir = os.path.join(thermal_root, c)
        r_dir = os.path.join(radar_root, c, "range_doppler")

        t_files = sorted(glob.glob(os.path.join(t_dir, "*.png")))
        r_files = sorted(glob.glob(os.path.join(r_dir, "*.png")))

        if use_every_third_thermal:
            t_files = t_files[::3]

        if not t_files or not r_files:
            print(f"Skipping class {c} (empty folder)")
            continue

        t_pairs = sorted([(extract_timestamp(f), f) for f in t_files], key=lambda x: x[0])
        r_pairs = sorted([(extract_timestamp(f), f) for f in r_files], key=lambda x: x[0])

        radar_timestamps = [ts for ts, _ in r_pairs]

        class_dts = []
        for t_ts, _ in t_pairs:
            j = find_nearest_radar_index(t_ts, radar_timestamps)
            r_ts, _ = r_pairs[j]
            dt = abs(t_ts - r_ts)
            class_dts.append(dt)
            all_dts.append(dt)

        class_dts = np.array(class_dts, dtype=np.int64)
        print(f"\nClass: {c}")
        print(f"  pairs:   {len(class_dts)}")
        print(f"  min dt:  {class_dts.min()}")
        print(f"  median:  {np.median(class_dts):.0f}")
        print(f"  mean:    {class_dts.mean():.0f}")
        print(f"  p90:     {np.percentile(class_dts, 90):.0f}")
        print(f"  p95:     {np.percentile(class_dts, 95):.0f}")
        print(f"  p99:     {np.percentile(class_dts, 99):.0f}")
        print(f"  max dt:  {class_dts.max()}")

    all_dts = np.array(all_dts, dtype=np.int64)
    print("\n========== OVERALL ==========")
    print(f"total pairs: {len(all_dts)}")
    print(f"min dt:      {all_dts.min()}")
    print(f"median dt:   {np.median(all_dts):.0f}")
    print(f"mean dt:     {all_dts.mean():.0f}")
    print(f"p90 dt:      {np.percentile(all_dts, 90):.0f}")
    print(f"p95 dt:      {np.percentile(all_dts, 95):.0f}")
    print(f"p99 dt:      {np.percentile(all_dts, 99):.0f}")
    print(f"max dt:      {all_dts.max()}")

    recommended = int(np.percentile(all_dts, 95))
    print(f"\nRecommended max_time_diff (95th percentile): {recommended}")

    return all_dts

if __name__ == "__main__":
    thermal_root = r"D:/flir/data/extracted/thermal_extracted"
    radar_root   = r"D:/flir/data/extracted/radar_extracted"

    all_dts = analyze_time_diffs(thermal_root, radar_root, use_every_third_thermal=True)