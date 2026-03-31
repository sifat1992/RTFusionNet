# -*- coding: utf-8 -*-

"""
Created on Fri Mar 27 11:47:45 2026

@author: 16626
"""

"""
Split-first timestamp-based thermal-radar pairing for two-stream fusion.

What I did:
1) Discover samples per class (thermal files and radar files separately)
2) Split thermal files and radar files FIRST inside each class
3) Pair only within each split
4) Use a max_time_diff threshold to drop bad matches

This avoids pairing everything first and then leaking repeated radar frames
across train/val/test.
"""

import os
import re
import glob
import bisect
import random
from collections import defaultdict
import tensorflow as tf
from collections import Counter

AUTOTUNE = tf.data.AUTOTUNE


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


def _split_list(items, train_ratio=0.7, val_ratio=0.15, seed=42):
    #items = list(items)
    items = sorted(items, key=extract_timestamp)
    # rng = random.Random(seed)
    # rng.shuffle(items)

    n = len(items)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_items = items[:n_train]
    val_items = items[n_train:n_train + n_val]
    test_items = items[n_train + n_val:]
    return train_items, val_items, test_items


def _timestamped_files(file_list):
    pairs = []
    for f in file_list:
        try:
            pairs.append((extract_timestamp(f), f))
        except ValueError as e:
            print(e)
    pairs.sort(key=lambda x: x[0])
    return pairs


def discover_class_files(root_thermal, root_radar):
    class_names = sorted([
        d for d in os.listdir(root_thermal)
        if os.path.isdir(os.path.join(root_thermal, d))
    ])

    out = {}
    for c in class_names:
        t_dir = os.path.join(root_thermal, c)
        r_dir = os.path.join(root_radar, c, "range_doppler")

        t_files = sorted(glob.glob(os.path.join(t_dir, "*.png")))
        t_files = t_files[::3]# dropped some t files!!!!
        r_files = sorted(glob.glob(os.path.join(r_dir, "*.png")))

        if len(t_files) == 0 or len(r_files) == 0:
            print(f"Skipping class '{c}' because one folder is empty.")
            continue

        out[c] = {
            "thermal": t_files,
            "radar": r_files,
        }
    return out


def split_class_files(root_thermal, root_radar, train_ratio=0.7, val_ratio=0.15, seed=42):
    discovered = discover_class_files(root_thermal, root_radar)

    split_dict = {}
    for idx, c in enumerate(sorted(discovered.keys())):
        t_train, t_val, t_test = _split_list(
            discovered[c]["thermal"], train_ratio=train_ratio, val_ratio=val_ratio, seed=seed
        )
        r_train, r_val, r_test = _split_list(
            discovered[c]["radar"], train_ratio=train_ratio, val_ratio=val_ratio, seed=seed
        )

        split_dict[c] = {
            "label": idx,
            "train": {"thermal": t_train, "radar": r_train},
            "val":   {"thermal": t_val,   "radar": r_val},
            "test":  {"thermal": t_test,  "radar": r_test},
        }

        print(
            f"[{c}] thermal split: train={len(t_train)}, val={len(t_val)}, test={len(t_test)} | "
            f"radar split: train={len(r_train)}, val={len(r_val)}, test={len(r_test)}"
        )

    class_names = sorted(split_dict.keys())
    return split_dict, class_names


def pair_within_split(split_dict, split_name="train", max_time_diff=None):
    thermal_paths = []
    radar_paths = []
    labels = []

    radar_reuse_counter = defaultdict(int)

    for c in sorted(split_dict.keys()):
        label = split_dict[c]["label"]

        t_files = split_dict[c][split_name]["thermal"]
        r_files = split_dict[c][split_name]["radar"]

        t_pairs = _timestamped_files(t_files)
        r_pairs = _timestamped_files(r_files)

        if len(t_pairs) == 0 or len(r_pairs) == 0:
            print(f"Skipping class '{c}' in split '{split_name}' because valid files are missing.")
            continue

        radar_timestamps = [ts for ts, _ in r_pairs]

        kept = 0
        skipped = 0

        for t_ts, t_path in t_pairs:
            j = find_nearest_radar_index(t_ts, radar_timestamps)
            r_ts, r_path = r_pairs[j]

            dt = abs(t_ts - r_ts)

            if max_time_diff is not None and dt > max_time_diff:
                skipped += 1
                continue

            thermal_paths.append(t_path)
            radar_paths.append(r_path)
            labels.append(label)
            radar_reuse_counter[r_path] += 1
            kept += 1

        print(
            f"[{split_name}] class '{c}': thermal={len(t_pairs)}, radar={len(r_pairs)}, "
            f"paired={kept}, skipped={skipped}"
        )

    reused = sum(1 for _, v in radar_reuse_counter.items() if v > 1)
    max_reuse = max(radar_reuse_counter.values()) if radar_reuse_counter else 0
    print(
        f"[{split_name}] total pairs={len(labels)} | "
        f"unique radar used={len(radar_reuse_counter)} | "
        f"reused radar frames={reused} | max radar reuse={max_reuse}"
    )
    print(f"[{split_name}] label counts:", dict(Counter(labels)))
    return thermal_paths, radar_paths, labels


def decode_image(path, img_size=128, channels=3):
    img_bytes = tf.io.read_file(path)
    img = tf.io.decode_image(img_bytes, channels=channels, expand_animations=False)
    img = tf.image.resize(img, (img_size, img_size))
    img = tf.cast(img, tf.float32) / 255.0
    return img


def make_two_stream_dataset(
    thermal_paths,
    radar_paths,
    labels,
    img_size=128,
    thermal_channels=1,
    radar_channels=3,
    batch_size=16,
    shuffle=True,
):
    ds = tf.data.Dataset.from_tensor_slices((thermal_paths, radar_paths, labels))

    if shuffle:
        ds = ds.shuffle(buffer_size=len(labels), reshuffle_each_iteration=True)

    def _load(t_path, r_path, y):
        t = decode_image(t_path, img_size=img_size, channels=thermal_channels)
        r = decode_image(r_path, img_size=img_size, channels=radar_channels)
        return (t, r), y

    ds = ds.map(_load, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(AUTOTUNE)
    return ds
