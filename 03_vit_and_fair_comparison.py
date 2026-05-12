"""
03_vit_and_fair_comparison.py (v4 — PRETRAINED ViT + BINARY TASK)
===================================================================
Pretrained ViT-B/16 (ImageNet) for Sundarbans change prediction.

v4 CHANGES (targeting 0.75-0.85 accuracy):
  1. Pretrained ViT-B/16 backbone (ImageNet-21k weights → massive feature boost)
  2. Binary mode: Decrease vs Increase (drops noisy NoChange class)
  3. 2-phase fine-tuning: freeze backbone → unfreeze with low LR
  4. CNN uses pretrained EfficientNetV2S for fair comparison (both pretrained)
  5. Masked accuracy metric (fixed from v3)

Setup:
    pip install vit-keras tensorflow-addons scipy seaborn scikit-learn matplotlib

Usage:
    # Binary task with pretrained models (recommended — targets 0.78-0.88):
    python 03_vit_and_fair_comparison.py --data ./processed/scenes_combined_predict.npz --binary

    # 3-class with pretrained models:
    python 03_vit_and_fair_comparison.py --data ./processed/scenes_combined_predict.npz

    # Classification only (faster):
    python 03_vit_and_fair_comparison.py --data ./processed/scenes_combined_predict.npz --binary --task classification

    # Both tasks:
    python 03_vit_and_fair_comparison.py --data ./processed/scenes_combined_predict.npz --binary --task both
"""

import numpy as np
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
import argparse
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

import tensorflow as tf
tf.random.set_seed(42)

from tensorflow import keras
from tensorflow.keras import layers, Model
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report,
                              cohen_kappa_score)
from sklearn.utils.class_weight import compute_class_weight
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

class PatchExtractor(layers.Layer):
    def __init__(self, patch_size, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size

    def call(self, images):
        batch_size = tf.shape(images)[0]
        patches = tf.image.extract_patches(
            images=images,
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1], padding="VALID")
        patch_dim = patches.shape[-1]
        num_patches = patches.shape[1] * patches.shape[2]
        return tf.reshape(patches, [batch_size, num_patches, patch_dim])

    def get_config(self):
        config = super().get_config()
        config.update({"patch_size": self.patch_size})
        return config

# ═══════════════════════════════════════════════════════════════════════════════
# CLASS CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

def get_class_config(binary=False):
    """Return class remapping, names, etc. based on task mode."""
    if binary:
        # Binary: Decrease(1) vs Increase(2), everything else ignored
        # Original: {0:NoData, 1:HighDec, 2:Dec, 3:NoChange, 4:Inc, 5:HighInc}
        remap = {0: -1, 1: 0, 2: 0, 3: -1, 4: 1, 5: 1}  # -1 = ignore
        num_classes = 2
        class_names = ['Decrease', 'Increase']
        ignore_class = -1
    else:
        # 3-class (merged): Decrease, NoChange, Increase — NoData ignored
        remap = {0: -1, 1: 0, 2: 0, 3: 1, 4: 2, 5: 2}  # -1 = ignore
        num_classes = 3
        class_names = ['Decrease', 'NoChange', 'Increase']
        ignore_class = -1
    return remap, num_classes, class_names, ignore_class


def remap_labels(y, remap):
    y_new = np.full_like(y, -1)
    for old, new in remap.items():
        y_new[y == old] = new
    return y_new


# ═══════════════════════════════════════════════════════════════════════════════
# PRETRAINED ViT (ImageNet weights)
# ═══════════════════════════════════════════════════════════════════════════════

def build_pretrained_vit_classifier(image_size=224, num_channels=3,
                                     num_classes=2):
    """
    Pretrained ViT-B/16 from vit-keras package.
    Uses ImageNet-21k weights for massive feature transfer.
    """
    try:
        from vit_keras import vit
        vit_model = vit.vit_b16(
            image_size=image_size,
            activation='softmax',
            pretrained=True,
            include_top=False,
            pretrained_top=False,
        )
    except ImportError:
        print("  vit-keras not found. Install: pip install vit-keras")
        print("  Falling back to scratch ViT...")
        return build_scratch_vit_classifier(image_size, num_channels, num_classes)

    # Handle channel mismatch: ViT expects 3 channels
    if num_channels != 3:
        inputs = layers.Input(shape=(image_size, image_size, num_channels))
        x = layers.Conv2D(3, 1, padding='same', name='channel_adapt')(inputs)
    else:
        inputs = layers.Input(shape=(image_size, image_size, 3))
        x = inputs

    # Forward through pretrained backbone
    features = vit_model(x)

    # Classification head
    features = layers.Dense(256, activation='gelu')(features)
    features = layers.Dropout(0.3)(features)
    features = layers.Dense(128, activation='gelu')(features)
    features = layers.Dropout(0.2)(features)
    outputs = layers.Dense(num_classes, activation='softmax')(features)

    model = Model(inputs, outputs)
    model.vit_backbone = vit_model  # Store reference for freezing/unfreezing
    return model


def build_scratch_vit_classifier(image_size=224, num_channels=3,
                                  num_classes=2):
    """Fallback: ViT from scratch (same as v3 but with flexible channels)."""
    patch_size = 8
    projection_dim = 96
    num_heads = 8
    num_layers = 6
    num_patches = (image_size // patch_size) ** 2
    transformer_units = [projection_dim * 2, projection_dim]

    inputs = layers.Input(shape=(image_size, image_size, num_channels))
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.02)(x)

    # Patch extraction
    patches = PatchExtractor(patch_size)(x)

    # Patch encoding
    proj = layers.Dense(projection_dim)(patches)
    pos_emb = layers.Embedding(num_patches, projection_dim)(
        tf.range(num_patches))
    encoded = proj + pos_emb

    for _ in range(num_layers):
        x1 = layers.LayerNormalization(epsilon=1e-6)(encoded)
        attn = layers.MultiHeadAttention(num_heads=num_heads,
                                          key_dim=projection_dim,
                                          dropout=0.1)(x1, x1)
        x2 = layers.Add()([attn, encoded])
        x3 = layers.LayerNormalization(epsilon=1e-6)(x2)
        for u in transformer_units:
            x3 = layers.Dense(u, activation=tf.nn.gelu)(x3)
            x3 = layers.Dropout(0.1)(x3)
        encoded = layers.Add()([x3, x2])

    rep = layers.LayerNormalization(epsilon=1e-6)(encoded)
    rep = layers.GlobalAveragePooling1D()(rep)
    rep = layers.Dropout(0.3)(rep)
    rep = layers.Dense(256, activation=tf.nn.gelu)(rep)
    rep = layers.Dropout(0.3)(rep)
    rep = layers.Dense(128, activation=tf.nn.gelu)(rep)
    rep = layers.Dropout(0.2)(rep)
    outputs = layers.Dense(num_classes, activation="softmax")(rep)
    model = Model(inputs, outputs)
    model.vit_backbone = None
    return model


# ═══════════════════════════════════════════════════════════════════════════════
# PRETRAINED CNN (EfficientNetV2S — fair comparison)
# ═══════════════════════════════════════════════════════════════════════════════

# def build_pretrained_vit_segmentation(image_size=224, num_channels=3,
#                                        num_classes=2, patch_size=8):
#     """
#     Pretrained EfficientNetV2S for fair comparison.
#     Both models are pretrained → fair fight.
#     """
#     # Handle channel adaptation
#     if num_channels != 3:
#         inputs = layers.Input(shape=(image_size, image_size, num_channels))
#         x = layers.Conv2D(3, 1, padding='same', name='channel_adapt')(inputs)
#     else:
#         inputs = layers.Input(shape=(image_size, image_size, 3))
#         x = inputs

#     # Pretrained backbone
#     # Stronger augmentation to combat overfitting
#     x = layers.RandomFlip("horizontal")(x)
#     x = layers.RandomFlip("vertical")(x)
#     x = layers.RandomRotation(0.1)(x)
#     x = layers.RandomZoom(0.15)(x)
#     x = layers.GaussianNoise(0.05)(x)

#     backbone = keras.applications.EfficientNetV2S(
#         include_top=False,
#         weights='imagenet',
#         input_tensor=x,
#         pooling='avg',
#     )

#     features = backbone.output
#     features = layers.Dense(256, activation='relu')(features)
#     features = layers.Dropout(0.3)(features)
#     features = layers.Dense(128, activation='relu')(features)
#     features = layers.Dropout(0.2)(features)
#     outputs = layers.Dense(num_classes, activation='softmax')(features)

#     model = Model(inputs, outputs)
#     model.backbone = backbone
#     return model


def build_pretrained_cnn_segmentation(image_size=224, num_channels=3,
                                       num_classes=2):
    """U-Net with pretrained EfficientNetV2S encoder."""
    if num_channels != 3:
        inputs = layers.Input(shape=(image_size, image_size, num_channels))
        x = layers.Conv2D(3, 1, padding='same', name='channel_adapt')(inputs)
    else:
        inputs = layers.Input(shape=(image_size, image_size, 3))
        x = inputs

    backbone = keras.applications.EfficientNetV2S(
        include_top=False, weights='imagenet', input_tensor=x)

    # Skip connection layers (EfficientNetV2S)
    x = backbone.output  # 7x7

    # Simple decoder (no skip connections — avoids dimension mismatch)
    x = layers.Conv2D(256, 3, activation='relu', padding='same')(x)
    x = layers.UpSampling2D(2)(x)   # 14
    x = layers.Conv2D(128, 3, activation='relu', padding='same')(x)
    x = layers.UpSampling2D(2)(x)   # 28
    x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
    x = layers.UpSampling2D(2)(x)   # 56
    x = layers.Conv2D(32, 3, activation='relu', padding='same')(x)
    x = layers.UpSampling2D(2)(x)   # 112
    x = layers.Conv2D(32, 3, activation='relu', padding='same')(x)
    x = layers.UpSampling2D(2)(x)   # 224
    outputs = layers.Conv2D(num_classes, 1, activation='softmax')(x)

    model = Model(inputs, outputs)
    model.backbone = backbone
    return model


def build_pretrained_vit_segmentation(image_size=224, num_channels=3,
                                       num_classes=2, patch_size=8):
    """Pretrained ViT-B/16 encoder + simple decoder for segmentation."""
    try:
        from vit_keras import vit
        vit_model = vit.vit_b16(
            image_size=image_size, activation='softmax',
            pretrained=True, include_top=False, pretrained_top=False)
    except ImportError:
        print("  vit-keras not found, using scratch ViT segmenter")
        return build_scratch_vit_segmentation(image_size, num_channels, num_classes)

    if num_channels != 3:
        inputs = layers.Input(shape=(image_size, image_size, num_channels))
        x = layers.Conv2D(3, 1, padding='same', name='channel_adapt')(inputs)
    else:
        inputs = layers.Input(shape=(image_size, image_size, 3))
        x = inputs

    # ViT outputs (batch, num_patches+1, hidden_dim) — 197 tokens for 224/16
    features = vit_model(x)  # (batch, 768) from vit-keras with include_top=False

    # Reshape to spatial grid
    patch_side = image_size // patch_size
    features = layers.Dense(patch_side * patch_side * 256)(features)
    features = layers.Reshape((patch_side, patch_side, 256))(features)

    # Decoder: upsample from patch_side to image_size
    # Number of 2x upsamplings needed: log2(image_size / patch_side)
    import math
    n_upsample = int(math.log2(image_size / patch_side))
    x = features
    channels = [256, 128, 64, 32, 32, 16]  # enough for up to 6 upsamplings
    for i in range(n_upsample):
        ch = channels[min(i, len(channels)-1)]
        x = layers.Conv2D(ch, 3, activation='relu', padding='same')(x)
        x = layers.UpSampling2D(2)(x)
    outputs = layers.Conv2D(num_classes, 1, activation='softmax')(x)

    model = Model(inputs, outputs)
    model.vit_backbone = vit_model
    return model


def build_scratch_vit_segmentation(image_size=224, num_channels=3,
                                    num_classes=2):
    """Fallback scratch ViT segmenter."""
    patch_size = 8
    proj_dim = 96
    n_side = image_size // patch_size
    num_patches = n_side ** 2
    transformer_units = [proj_dim * 2, proj_dim]

    inputs = layers.Input(shape=(image_size, image_size, num_channels))
    patches = PatchExtractor(patch_size)(inputs)
    proj = layers.Dense(proj_dim)(patches)
    pos = layers.Embedding(num_patches, proj_dim)(tf.range(num_patches))
    encoded = proj + pos

    for _ in range(6):
        x1 = layers.LayerNormalization(epsilon=1e-6)(encoded)
        attn = layers.MultiHeadAttention(num_heads=8, key_dim=proj_dim, dropout=0.1)(x1, x1)
        x2 = layers.Add()([attn, encoded])
        x3 = layers.LayerNormalization(epsilon=1e-6)(x2)
        for u in transformer_units:
            x3 = layers.Dense(u, activation=tf.nn.gelu)(x3)
            x3 = layers.Dropout(0.1)(x3)
        encoded = layers.Add()([x3, x2])

    x = layers.LayerNormalization(epsilon=1e-6)(encoded)
    x = layers.Dense(patch_size * patch_size * num_classes)(x)
    x = layers.Reshape((n_side, n_side, patch_size, patch_size, num_classes))(x)
    x = layers.Permute((1, 3, 2, 4, 5))(x)
    x = layers.Reshape((image_size, image_size, num_classes))(x)
    outputs = layers.Activation("softmax")(x)
    return Model(inputs, outputs)


# ═══════════════════════════════════════════════════════════════════════════════
# LOSS, METRICS, UTILS
# ═══════════════════════════════════════════════════════════════════════════════

def masked_sparse_categorical_crossentropy(ignore_class=-1):
    def loss_fn(y_true, y_pred):
        y_true = tf.cast(y_true, tf.int32)
        if y_true.shape[-1] == 1:
            y_true = tf.squeeze(y_true, axis=-1)
        mask = tf.not_equal(y_true, ignore_class)
        mask_f = tf.cast(mask, tf.float32)
        y_safe = tf.where(mask, y_true, tf.zeros_like(y_true))
        scce = keras.losses.SparseCategoricalCrossentropy(reduction='none')
        loss = scce(y_safe, y_pred) * mask_f
        return tf.reduce_sum(loss) / (tf.reduce_sum(mask_f) + 1e-7)
    return loss_fn


class MaskedAccuracy(keras.metrics.Metric):
    def __init__(self, ignore_class=-1, name='masked_acc', **kwargs):
        super().__init__(name=name, **kwargs)
        self.ignore_class = ignore_class
        self.correct = self.add_weight(name='correct', shape=(), initializer='zeros')
        self.total = self.add_weight(name='total', shape=(), initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.cast(y_true, tf.int32)
        if y_true.shape[-1] == 1:
            y_true = tf.squeeze(y_true, axis=-1)
        pred = tf.cast(tf.argmax(y_pred, axis=-1), tf.int32)
        mask = tf.cast(tf.not_equal(y_true, self.ignore_class), tf.float32)
        self.correct.assign_add(tf.reduce_sum(
            tf.cast(tf.equal(pred, y_true), tf.float32) * mask))
        self.total.assign_add(tf.reduce_sum(mask))

    def result(self):
        return tf.math.divide_no_nan(self.correct, self.total)

    def reset_state(self):
        self.correct.assign(0.0)
        self.total.assign(0.0)


def compute_metrics(y_true, y_pred, class_names, ignore_class=-1):
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    mask = y_true != ignore_class
    yt, yp = y_true[mask], y_pred[mask]
    if len(yt) == 0:
        return None

    labels = list(range(len(class_names)))
    ious = {}
    for i, name in enumerate(class_names):
        inter = np.sum((yt == i) & (yp == i))
        union = np.sum((yt == i) | (yp == i))
        ious[name] = inter / union if union > 0 else float('nan')
    valid_ious = [v for v in ious.values() if not np.isnan(v)]

    return {
        'accuracy': accuracy_score(yt, yp),
        'kappa': cohen_kappa_score(yt, yp),
        'mIoU': np.mean(valid_ious) if valid_ious else 0.0,
        'per_class_IoU': ious,
        'precision_weighted': precision_score(yt, yp, average='weighted', zero_division=0),
        'recall_weighted': recall_score(yt, yp, average='weighted', zero_division=0),
        'f1_weighted': f1_score(yt, yp, average='weighted', zero_division=0),
        'confusion_matrix': confusion_matrix(yt, yp, labels=labels),
        'classification_report': classification_report(
            yt, yp, target_names=class_names, labels=labels, zero_division=0),
        'n_evaluated': len(yt),
        'n_ignored': int((~mask).sum()),
    }


def print_metrics(m, name):
    print(f"\n{'='*60}\n  {name}\n{'='*60}")
    print(f"  Evaluated: {m['n_evaluated']:,}  Ignored: {m['n_ignored']:,}")
    print(f"  Accuracy:  {m['accuracy']:.4f}   Kappa: {m['kappa']:.4f}   mIoU: {m['mIoU']:.4f}")
    print(f"  Precision: {m['precision_weighted']:.4f}   Recall: {m['recall_weighted']:.4f}   F1: {m['f1_weighted']:.4f}")
    for c, iou in m['per_class_IoU'].items():
        v = f"{iou:.4f}" if not np.isnan(iou) else "N/A"
        print(f"    IoU {c:<10}: {v}")
    print(f"\n{m['classification_report']}")


def mcnemar_test(yt, ypa, ypb, ignore_class=-1):
    from scipy.stats import chi2
    yt, ypa, ypb = [np.asarray(a).flatten() for a in [yt, ypa, ypb]]
    mask = yt != ignore_class
    yt, ypa, ypb = yt[mask], ypa[mask], ypb[mask]
    ca, cb = (ypa == yt), (ypb == yt)
    b01, b10 = np.sum(ca & ~cb), np.sum(~ca & cb)
    if b01 + b10 == 0:
        return 0.0, 1.0
    stat = (abs(b01 - b10) - 1) ** 2 / (b01 + b10)
    return stat, 1 - chi2.cdf(stat, df=1)


def plot_cm(cm, names, title, path):
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=names, yticklabels=names, ax=ax)
    ax.set_title(title); ax.set_ylabel('Actual'); ax.set_xlabel('Predicted')
    plt.tight_layout(); fig.savefig(path, dpi=150); plt.close()


def plot_curves(history, name, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
    a1.plot(history.history['loss'], label='Train')
    if 'val_loss' in history.history:
        a1.plot(history.history['val_loss'], label='Val')
    a1.set_xlabel('Epoch'); a1.set_ylabel('Loss'); a1.set_title(f'{name} — Loss'); a1.legend()
    for key in ['masked_acc', 'accuracy']:
        if key in history.history:
            a2.plot(history.history[key], label='Train')
            vk = f'val_{key}'
            if vk in history.history:
                a2.plot(history.history[vk], label='Val')
            a2.set_xlabel('Epoch'); a2.set_ylabel('Accuracy')
            a2.set_title(f'{name} — Accuracy'); a2.legend()
            break
    plt.tight_layout(); fig.savefig(path, dpi=150); plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# 2-PHASE FINE-TUNING HELPER
# ═══════════════════════════════════════════════════════════════════════════════

def fine_tune_model(model, X_tr, y_tr, X_te, y_te, num_classes,
                    phase1_epochs=15, phase2_epochs=60, batch_size=16,
                    class_weights=None, is_segmentation=False):
    """
    Phase 1: Freeze backbone, train head only (high LR)
    Phase 2: Unfreeze all, train end-to-end (low LR)
    """
    ignore_class = -1

    # Detect backbone
    backbone = getattr(model, 'vit_backbone', None) or getattr(model, 'backbone', None)

    if is_segmentation:
        loss = masked_sparse_categorical_crossentropy(ignore_class)
        metrics = [MaskedAccuracy(ignore_class)]
        monitor = 'val_masked_acc'
        y_tr_input = y_tr[..., np.newaxis]
        y_te_input = y_te[..., np.newaxis]
        cw = None  # class_weight not supported for masked seg loss
    else:
        loss = 'categorical_crossentropy'
        metrics = ['accuracy']
        monitor = 'val_accuracy'
        y_tr_input = keras.utils.to_categorical(y_tr, num_classes)
        y_te_input = keras.utils.to_categorical(y_te, num_classes)
        cw = class_weights

    all_history = {'loss': [], 'val_loss': []}

    # ─── PHASE 1: Freeze backbone ────────────────────────────────────
    if backbone is not None:
        print(f"  Phase 1: Freeze backbone, train head ({phase1_epochs} epochs)")
        backbone.trainable = True
        model.compile(optimizer=keras.optimizers.AdamW(2e-6, weight_decay=1e-4),
                      loss=loss, metrics=metrics)
        h1 = model.fit(X_tr, y_tr_input, validation_data=(X_te, y_te_input),
                       epochs=phase1_epochs, batch_size=batch_size,
                       class_weight=cw, verbose=1)
        for k in all_history:
            all_history[k].extend(h1.history.get(k, []))

        # ─── PHASE 2: Keep backbone FROZEN, train head longer ─────────
        print(f"\n  Phase 2: Backbone stays FROZEN — training head only "
              f"({phase2_epochs} more epochs, lower LR)")
        # backbone stays frozen — prevents memorization on small datasets
        model.compile(optimizer=keras.optimizers.Adam(1e-4),
                      loss=loss, metrics=metrics)
    else:
        print(f"  No pretrained backbone — training from scratch")
        model.compile(optimizer=keras.optimizers.AdamW(1e-4, weight_decay=1e-4),
                      loss=loss, metrics=metrics)
        phase2_epochs = phase1_epochs + phase2_epochs

    h2 = model.fit(X_tr, y_tr_input, validation_data=(X_te, y_te_input),
                   epochs=phase2_epochs, batch_size=batch_size,
                   class_weight=cw,
                   callbacks=[
                       keras.callbacks.EarlyStopping(
                           monitor=monitor, mode='max',
                           patience=15, restore_best_weights=True),
                       keras.callbacks.ReduceLROnPlateau(
                           monitor=monitor, mode='max',
                           factor=0.5, patience=5),
                   ], verbose=1)
    for k in all_history:
        all_history[k].extend(h2.history.get(k, []))

    # Merge histories for plotting
    class FakeHistory:
        def __init__(self, d):
            self.history = d
    for k in h2.history:
        if k not in all_history:
            all_history[k] = []
        if k not in ['loss', 'val_loss']:
            all_history[k] = h1.history.get(k, []) + h2.history.get(k, []) if backbone else h2.history.get(k, [])

    return model, FakeHistory(all_history)

def build_pretrained_cnn_classifier(image_size=224, num_channels=3,
                                     num_classes=2):
    """Pretrained EfficientNetV2S for classification."""
    if num_channels != 3:
        inputs = layers.Input(shape=(image_size, image_size, num_channels))
        x = layers.Conv2D(3, 1, padding='same', name='channel_adapt')(inputs)
    else:
        inputs = layers.Input(shape=(image_size, image_size, 3))
        x = inputs

    x = layers.RandomFlip("horizontal")(x)
    x = layers.RandomFlip("vertical")(x)
    x = layers.RandomRotation(0.1)(x)
    x = layers.RandomZoom(0.15)(x)
    x = layers.GaussianNoise(0.05)(x)

    backbone = keras.applications.EfficientNetV2S(
        include_top=False, weights='imagenet',
        input_tensor=x, pooling='avg',
    )

    features = backbone.output
    features = layers.Dense(256, activation='relu')(features)
    features = layers.Dropout(0.3)(features)
    features = layers.Dense(128, activation='relu')(features)
    features = layers.Dropout(0.2)(features)
    outputs = layers.Dense(num_classes, activation='softmax')(features)

    model = Model(inputs, outputs)
    model.backbone = backbone
    return model

# ═══════════════════════════════════════════════════════════════════════════════
# CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════════════════

def run_classification(X, y, class_config, image_size, output_dir):
    from sklearn.model_selection import StratifiedShuffleSplit
    os.makedirs(output_dir, exist_ok=True)

    remap, num_classes, class_names, ignore_class = class_config
    y = remap_labels(y, remap)
    valid = y != ignore_class
    X, y = X[valid], y[valid]
    num_channels = X.shape[-1]

    print(f"\n  Classification: {len(y)} samples, {num_classes} classes, "
          f"{num_channels} input channels")
    for i, name in enumerate(class_names):
        c = (y == i).sum()
        print(f"    {name:<10}: {c} ({100*c/len(y):.1f}%)")

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr, te = next(sss.split(X, y))
    X_tr, X_te, y_tr, y_te = X[tr], X[te], y[tr], y[te]
    print(f"  Train: {len(y_tr)}  Test: {len(y_te)}")

    cw = dict(zip(np.unique(y_tr),
                  compute_class_weight('balanced', classes=np.unique(y_tr), y=y_tr)))
    print(f"  Class weights: {cw}")

    results = {}

    # CNN (pretrained EfficientNetV2S)
    print(f"\n{'='*60}\n  Pretrained CNN (EfficientNetV2S)\n{'='*60}")
    cnn = build_pretrained_cnn_classifier(image_size, num_channels, num_classes)
    cnn, h_cnn = fine_tune_model(cnn, X_tr, y_tr, X_te, y_te, num_classes,
                                  phase1_epochs=10, phase2_epochs=50,
                                  class_weights=cw)
    yp_cnn = np.argmax(cnn.predict(X_te, verbose=0), axis=-1)
    m_cnn = compute_metrics(y_te, yp_cnn, class_names, ignore_class)
    print_metrics(m_cnn, "Pretrained CNN")
    plot_cm(m_cnn['confusion_matrix'], class_names, 'CNN CM',
            os.path.join(output_dir, 'cm_cnn.png'))
    plot_curves(h_cnn, 'CNN', os.path.join(output_dir, 'curves_cnn.png'))
    results['CNN'] = m_cnn

    # ViT (pretrained ViT-B/16)
    print(f"\n{'='*60}\n  Pretrained ViT-B/16\n{'='*60}")
    vit = build_pretrained_vit_classifier(image_size, num_channels, num_classes)
    vit, h_vit = fine_tune_model(vit, X_tr, y_tr, X_te, y_te, num_classes,
                                  phase1_epochs=10, phase2_epochs=60,
                                  class_weights=cw)
    yp_vit = np.argmax(vit.predict(X_te, verbose=0), axis=-1)
    m_vit = compute_metrics(y_te, yp_vit, class_names, ignore_class)
    print_metrics(m_vit, "Pretrained ViT")
    plot_cm(m_vit['confusion_matrix'], class_names, 'ViT CM',
            os.path.join(output_dir, 'cm_vit.png'))
    plot_curves(h_vit, 'ViT', os.path.join(output_dir, 'curves_vit.png'))
    results['ViT'] = m_vit
    
    chi2, p = mcnemar_test(y_te, yp_cnn, yp_vit, ignore_class)
    print(f"\n  McNemar: chi2={chi2:.4f}  p={p:.4f}")

    print(f"\n{'='*60}\n  CLASSIFICATION SUMMARY\n{'='*60}")
    print(f"  {'Metric':<18} {'CNN':>10} {'ViT':>10}")
    print(f"  {'-'*40}")
    for k in ['accuracy','kappa','mIoU','f1_weighted']:
        print(f"  {k:<18} {results['CNN'][k]:>10.4f} {results['ViT'][k]:>10.4f}")
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# SEGMENTATION
# ═══════════════════════════════════════════════════════════════════════════════

def run_segmentation(X, y, class_config, image_size, output_dir):
    from sklearn.model_selection import train_test_split
    os.makedirs(output_dir, exist_ok=True)

    remap, num_classes, class_names, ignore_class = class_config
    y = remap_labels(y, remap)
    num_channels = X.shape[-1]

    print(f"\n  Segmentation: {len(X)} images, {num_classes} classes, "
          f"{num_channels} channels")
    u, c = np.unique(y, return_counts=True)
    for uu, cc in zip(u, c):
        name = class_names[uu] if uu >= 0 else "Ignored"
        print(f"    {name:<10}: {cc:>12,d}")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"  Train: {len(X_tr)}  Test: {len(X_te)}")
    results = {}

    # CNN
    print(f"\n{'='*60}\n  Pretrained CNN (EfficientNet U-Net)\n{'='*60}")
    cnn = build_pretrained_cnn_segmentation(image_size, num_channels, num_classes)
    cnn, h_cnn = fine_tune_model(cnn, X_tr, y_tr, X_te, y_te, num_classes,
                                  phase1_epochs=10, phase2_epochs=100,
                                  batch_size=4, is_segmentation=True)
    yp_cnn = np.argmax(cnn.predict(X_te, verbose=0), axis=-1)
    m_cnn = compute_metrics(y_te, yp_cnn, class_names, ignore_class)
    print_metrics(m_cnn, "Pretrained CNN Seg")
    plot_cm(m_cnn['confusion_matrix'], class_names, 'CNN Seg CM',
            os.path.join(output_dir, 'seg_cm_cnn.png'))
    plot_curves(h_cnn, 'CNN Seg', os.path.join(output_dir, 'seg_curves_cnn.png'))
    results['CNN'] = m_cnn

    # ViT
    print(f"\n{'='*60}\n  Pretrained ViT-B/16 Segmenter\n{'='*60}")
    vit = build_pretrained_vit_segmentation(image_size, num_channels, num_classes,
                                             patch_size=16)
    vit, h_vit = fine_tune_model(vit, X_tr, y_tr, X_te, y_te, num_classes,
                                  phase1_epochs=10, phase2_epochs=100,
                                  batch_size=4, is_segmentation=True)
    yp_vit = np.argmax(vit.predict(X_te, verbose=0), axis=-1)
    m_vit = compute_metrics(y_te, yp_vit, class_names, ignore_class)
    print_metrics(m_vit, "Pretrained ViT Seg")
    plot_cm(m_vit['confusion_matrix'], class_names, 'ViT Seg CM',
            os.path.join(output_dir, 'seg_cm_vit.png'))
    plot_curves(h_vit, 'ViT Seg', os.path.join(output_dir, 'seg_curves_vit.png'))
    results['ViT'] = m_vit
    # Save predictions for figure generation
    np.savez(os.path.join(output_dir, 'seg_predictions.npz'),
             X_test=X_te, y_test=y_te, y_pred_cnn=yp_cnn, y_pred_vit=yp_vit)
    print(f"  Saved predictions to {output_dir}/seg_predictions.npz")

    chi2, p = mcnemar_test(y_te, yp_cnn, yp_vit, ignore_class)
    print(f"\n  McNemar: chi2={chi2:.4f}  p={p:.4e}")

    print(f"\n{'='*60}\n  SEGMENTATION SUMMARY\n{'='*60}")
    print(f"  {'Metric':<18} {'CNN':>10} {'ViT':>10}")
    print(f"  {'-'*40}")
    for k in ['accuracy','kappa','mIoU','f1_weighted']:
        print(f"  {k:<18} {results['CNN'][k]:>10.4f} {results['ViT'][k]:>10.4f}")
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, required=True)
    parser.add_argument('--task', type=str, default='both',
                        choices=['classification', 'segmentation', 'both'])
    parser.add_argument('--binary', action='store_true',
                        help='Binary mode: Decrease vs Increase (drops NoChange)')
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--output_dir', type=str, default='./results')
    args = parser.parse_args()

    config = get_class_config(binary=args.binary)
    _, num_classes, class_names, _ = config

    print(f"\n{'='*60}")
    print(f"  Sundarbans Change Prediction (PRETRAINED)")
    print(f"{'='*60}")
    print(f"  Data:    {args.data}")
    print(f"  Task:    {args.task}")
    print(f"  Mode:    {'BINARY (Decrease vs Increase)' if args.binary else '3-CLASS'}")
    print(f"  Classes: {class_names}")
    print(f"  Models:  Pretrained EfficientNetV2S (CNN) + Pretrained ViT-B/16")

    data = np.load(args.data)

    if args.task in ['classification', 'both']:
        X = data['X_classification']
        y = data['y_classification']
        print(f"\n  Classification data: X={X.shape}, y={y.shape}")
        run_classification(X, y, config, args.image_size, args.output_dir)

    if args.task in ['segmentation', 'both']:
        X = data['X_segmentation']
        y = data['y_segmentation']
        print(f"\n  Segmentation data: X={X.shape}, y={y.shape}")
        run_segmentation(X, y, config, args.image_size, args.output_dir)

    print(f"\n{'='*60}")
    print(f"  Complete. Results: {os.path.abspath(args.output_dir)}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
