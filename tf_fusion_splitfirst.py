# -*- coding: utf-8 -*-
"""
Created on Fri Mar 27 11:47:45 2026

@author: 16626
"""

import json
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import ModelCheckpoint
import simple_dataset_splitfirst as simple_dataset

lr=1e-4


def data_level_fusion(num_classes,
                      img_size=128,
                      thermal_channels=1,
                      radar_channels=3,
                      dropout=0.15):
    thermal_in = layers.Input(shape=(img_size, img_size, thermal_channels), name="thermal_input")
    radar_in   = layers.Input(shape=(img_size, img_size, radar_channels),   name="radar_input")

    x = layers.Concatenate(axis=-1, name="data_concat")([thermal_in, radar_in])

    x = layers.Conv2D(32, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPool2D(2)(x)
    x = layers.Dropout(0.15)(x)

    x = layers.Conv2D(64, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPool2D(2)(x)
    x = layers.Dropout(0.15)(x)

    x = layers.Conv2D(128, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPool2D(2)(x)
    x = layers.Dropout(0.15)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128)(x)
    x = layers.Dropout(0.15)(x)
    x = layers.ReLU()(x)
    out = layers.Dense(num_classes, activation="softmax", name="class")(x)

    return models.Model([thermal_in, radar_in], out, name="data_level_fusion")


def feature_level_fusion(num_classes,
                         img_size=128,
                         thermal_channels=1,
                         radar_channels=3,
                         dropout=0.15):
    thermal_in = layers.Input(shape=(img_size, img_size, thermal_channels), name="thermal_input")
    radar_in   = layers.Input(shape=(img_size, img_size, radar_channels),   name="radar_input")

    t = layers.Conv2D(32, 3, padding="same", use_bias=False)(thermal_in)
    t = layers.BatchNormalization()(t)
    t = layers.ReLU()(t)
    t = layers.MaxPool2D(2)(t)
    t = layers.Dropout(0.15)(t)

    t = layers.Conv2D(64, 3, padding="same", use_bias=False)(t)
    t = layers.BatchNormalization()(t)
    t = layers.ReLU()(t)
    t = layers.MaxPool2D(2)(t)
    t = layers.Dropout(0.15)(t)

    t = layers.Conv2D(128, 3, padding="same", use_bias=False)(t)
    t = layers.BatchNormalization()(t)
    t = layers.ReLU()(t)
    t = layers.MaxPool2D(2)(t)
    t = layers.GlobalAveragePooling2D(name="thermal_feat")(t)
    t = layers.Dropout(0.15)(t)

    r = layers.Conv2D(32, 3, padding="same", use_bias=False)(radar_in)
    r = layers.BatchNormalization()(r)
    r = layers.ReLU()(r)
    r = layers.MaxPool2D(2)(r)
    r = layers.Dropout(0.15)(r)

    r = layers.Conv2D(64, 3, padding="same", use_bias=False)(r)
    r = layers.BatchNormalization()(r)
    r = layers.ReLU()(r)
    r = layers.MaxPool2D(2)(r)
    r = layers.Dropout(0.15)(r)

    r = layers.Conv2D(128, 3, padding="same", use_bias=False)(r)
    r = layers.BatchNormalization()(r)
    r = layers.ReLU()(r)
    r = layers.MaxPool2D(2)(r)
    r = layers.GlobalAveragePooling2D(name="radar_feat")(r)
    r = layers.Dropout(0.15)(r)

    f = layers.Concatenate(name="feature_concat")([t, r])
    f = layers.Dense(256, activation="relu")(f)
    f = layers.Dropout(dropout)(f)
    out = layers.Dense(num_classes, activation="softmax", name="class")(f)

    return models.Model([thermal_in, radar_in], out, name="feature_level_fusion_2d")


def compile_model(model, lr=lr):
    model.compile(
        tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


if __name__ == "__main__":
    num_classes = 8
    img_size = 128
    thermal_channels = 1
    radar_channels = 3
    batch_size = 4

    thermal_root = r"D:/flir/data/extracted/thermal_extracted"
    radar_root   = r"D:/flir/data/extracted/radar_extracted"

  
    # Time_step calculation!!!!!!!!!!!!!!!!!!!!!!!!

    max_time_diff = 100_000_000

    model = feature_level_fusion(
        num_classes=num_classes,
        img_size=img_size,
        thermal_channels=thermal_channels,
        radar_channels=radar_channels
    )
    model = compile_model(model, lr=lr)
    model.summary()

    split_dict, class_names = simple_dataset.split_class_files(
        thermal_root,
        radar_root,
        train_ratio=0.70,
        val_ratio=0.15,
        seed=42
    )

    t_tr, r_tr, y_tr = simple_dataset.pair_within_split(
        split_dict, split_name="train", max_time_diff=max_time_diff
    )
    t_val, r_val, y_val = simple_dataset.pair_within_split(
        split_dict, split_name="val", max_time_diff=max_time_diff
    )
    t_te, r_te, y_te = simple_dataset.pair_within_split(
        split_dict, split_name="test", max_time_diff=max_time_diff
    )

    print("Classes:", class_names)
    print("Train pairs:", len(y_tr))
    print("Val pairs:", len(y_val))
    print("Test pairs:", len(y_te))

    train_ds = simple_dataset.make_two_stream_dataset(
        t_tr, r_tr, y_tr,
        img_size=img_size,
        thermal_channels=thermal_channels,
        radar_channels=radar_channels,
        batch_size=batch_size,
        shuffle=True
    )

    val_ds = simple_dataset.make_two_stream_dataset(
        t_val, r_val, y_val,
        img_size=img_size,
        thermal_channels=thermal_channels,
        radar_channels=radar_channels,
        batch_size=batch_size,
        shuffle=False
    )

    test_ds = simple_dataset.make_two_stream_dataset(
        t_te, r_te, y_te,
        img_size=img_size,
        thermal_channels=thermal_channels,
        radar_channels=radar_channels,
        batch_size=batch_size,
        shuffle=False
    )

    checkpoint_path = "D:/RT/Two-Stream-Network-PyTorch/final/tf_data/paths/best_data_fusion_splitfirst.keras"

    checkpoint_cb = ModelCheckpoint(
        filepath=checkpoint_path,
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        save_weights_only=False,
        verbose=1
    )
    
    history = model.fit(
        train_ds,
        epochs=20,
        validation_data=val_ds,
        callbacks=[checkpoint_cb]
    )

    with open("D:/RT/Two-Stream-Network-PyTorch/final/tf_data/paths/history_data_fusion_splitfirst.json", "w") as f:
        json.dump(history.history, f)
    print("History saved.")

    test_loss, test_acc = model.evaluate(test_ds, verbose=2)
    print("Test Loss:", test_loss)
    print("Test Accuracy:", test_acc)
    print("Best model saved to:", checkpoint_path)
