# CIFAR-10 Image Classification with CNN

Custom Convolutional Neural Network trained on CIFAR-10 (60,000 images, 10 classes). Achieves **88.57% test accuracy** with data augmentation. The notebook includes architecture design, a systematic ablation study of regularization and optimization choices, and a detailed error analysis.

## Results

| Configuration | Test Accuracy | Precision | Recall |
|---|---|---|---|
| Without data augmentation | 86.17% | 87.49% | 85.36% |
| With data augmentation | **88.57%** | **90.01%** | **87.31%** |

Trained on an NVIDIA GeForce RTX 4080 SUPER (~3m 21s per run).

## Architecture

Three convolutional blocks followed by a classification head:

```
Input (32×32×3)
  └─ Block 1: Conv2D(32) → BN → ReLU → Conv2D(32) → BN → ReLU → MaxPool → Dropout(0.25)
  └─ Block 2: Conv2D(64) → BN → ReLU → Conv2D(64) → BN → ReLU → MaxPool → Dropout(0.25)
  └─ Block 3: Conv2D(128) → BN → ReLU → Conv2D(128) → BN → ReLU → MaxPool → Dropout(0.25)
  └─ Dense(512) → BN → Dropout(0.5) → Dense(10, softmax)
Total parameters: 1,345,066
```

The `CNNModel` class encapsulates architecture definition, compilation, training, evaluation, and visualization.

## What's in the notebook

1. **Baseline model** — architecture without augmentation, trained with Adam.
2. **Data augmentation** — using `tf.data.Dataset` pipelines (not the deprecated `ImageDataGenerator`): horizontal flip, random crop, brightness/contrast jitter.
3. **LRonPlateau callback** — reduces learning rate when validation loss plateaus.
4. **Ablation study** — documents and discards:
   - L2 weight regularization (no improvement)
   - Activation functions: LeakyReLU vs ELU vs ReLU (ReLU wins)
   - Optimizers: RMSProp vs SGD vs Adam
   - Fully-connected baseline (< 50% accuracy)
   - Architectures with additional dense layers
5. **Error analysis** — confusion matrix + per-class classification report. Identifies systematic confusions: dog/cat, bird/airplane, car/truck.
6. **Architecture visualization** — rendered with `visualkeras`.

## Quick start

```bash
uv venv
uv pip install -r requirements.txt

jupyter notebook cifar10_cnn.ipynb
```

CIFAR-10 is downloaded automatically by Keras on first run (~170 MB).

## Dependencies

| Package | Role |
|---|---|
| `tensorflow` | Model definition, training, `tf.data` pipelines |
| `numpy` | Array operations |
| `matplotlib` | Training curves, confusion matrix plots |
| `seaborn` | Styled heatmaps |
| `scikit-learn` | `classification_report`, `confusion_matrix` |
| `visualkeras` | Architecture diagram rendering |
| `pillow` | Required by `visualkeras` |
