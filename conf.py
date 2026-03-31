# -*- coding: utf-8 -*-
"""
Created on Sat Mar 28 10:06:24 2026

@author: 16626
"""

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import simple_dataset_splitfirst as simple_dataset

# --- config ---
thermal_root = r"D:/flir/data/extracted/thermal_extracted"
radar_root   = r"D:/flir/data/extracted/radar_extracted"
img_size     = 128
batch_size   = 4
max_time_diff = 100_000_000

class_names = [
    "Monster Truck",
    "McLaren Sports",
    "Small Buggy",
    "Mars",
    "Piyush",
    "Ayan",
    "Sifat",
    "Environment"
]

# loading the test splil-----------------------------
split_dict, _ = simple_dataset.split_class_files(
    thermal_root, radar_root, train_ratio=0.70, val_ratio=0.15, seed=42
)
t_te, r_te, y_te = simple_dataset.pair_within_split(
    split_dict, split_name="test", max_time_diff=max_time_diff
)
test_ds = simple_dataset.make_two_stream_dataset(
    t_te, r_te, y_te,
    img_size=img_size,
    thermal_channels=1,
    radar_channels=3,
    batch_size=batch_size,
    shuffle=False
)

# loading models----------------------------------
data_model    = tf.keras.models.load_model(
    r"D:/RT/Two-Stream-Network-PyTorch/final/tf_data/paths/best_data_fusion_splitfirst.keras"
)
feature_model = tf.keras.models.load_model(
    r"D:/RT/Two-Stream-Network-PyTorch/final/tf_data/paths/best_feature_fusion_splitfirst.keras"
)

# predicting-----------------------------------------------
def get_preds(model, ds):
    y_true, y_pred = [], []
    for (t, r), y in ds:
        preds = model.predict([t, r], verbose=0)
        y_pred.extend(np.argmax(preds, axis=1))
        y_true.extend(y.numpy())
    return np.array(y_true), np.array(y_pred)

y_true_d, y_pred_d = get_preds(data_model, test_ds)
y_true_f, y_pred_f = get_preds(feature_model, test_ds)

# plotting----------------------------------------------------------------------
def plot_cm(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                ax=ax, linewidths=0.5)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()
    print(f"\n{title}")
    print(classification_report(y_true, y_pred, target_names=class_names))

plot_cm(y_true_d, y_pred_d,
        "Data-Level Fusion — Confusion Matrix",
        "cm_data_fusion.png")

plot_cm(y_true_f, y_pred_f,
        "Feature-Level Fusion — Confusion Matrix",
        "cm_feature_fusion.png")