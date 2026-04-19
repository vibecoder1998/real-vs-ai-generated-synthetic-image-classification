# Real vs AI-Generated Synthetic Image Classification

## CNN-Based Classification System using CIFAKE Dataset

**Author:** Dara NEB  
**Date Generated:** April 19, 2026  
**Notebook:** `CIFAKE_Real_and_AI_Generated_Synthetic_Images_Classifier_Dara_NEB.ipynb`

---

## 📋 Executive Summary

This project implements a deep learning-based solution to distinguish between real and AI-generated images using Convolutional Neural Networks (CNNs). With the proliferation of generative models (GANs, diffusion models, etc.), synthetic images have become increasingly realistic, necessitating automated detection systems. This work addresses this challenge through a robust binary classification system trained on the CIFAKE dataset.

---

## 🎯 Problem Statement

**Challenge:** Differentiate between real and AI-generated images with high accuracy.

**Motivation:**
- Generative models have reached human-parity performance in image synthesis
- Risk of misinformation and content authenticity fraud
- Need for automated detection surpassing human perception
- Application domains: social media moderation, digital forensics, content authenticity verification

**Classification Task:** Binary classification (Real vs AI-Generated)

---

## 📊 Dataset: CIFAKE

### Dataset Source
- **Source:** Kaggle (birdy654/cifake-real-and-ai-generated-synthetic-images)
- **Download Method:** KaggleHub API integration
- **Format:** ImageFolder structure with separate train/test splits

### Dataset Statistics
- **Classes:** 2 (Real, AI-Generated)
- **Image Size:** 32 × 32 pixels (CIFAR-10 compatible)
- **Channels:** 3 (RGB)
- **Batch Size:** 256 (training), 128 (testing)
- **Data Workers:** 2 with pinned memory for GPU optimization

### Data Preprocessing

#### Normalization Statistics (CIFAKE-100)
```
Mean: (0.4914, 0.4822, 0.4465)
Std:  (0.2470, 0.2435, 0.2616)
```

#### Training Augmentation Pipeline
1. **Random Crop:** 32×32 with 4-pixel padding
2. **Random Horizontal Flip:** 50% probability
3. **AutoAugment:** CIFAR-10 policy (learned augmentation strategies)
4. **Random Erasing:** 25% probability (occlusion-based regularization)
5. **Normalization:** Channel-wise standardization

#### Validation/Test Transform
- **ToTensor:** Convert PIL Image to PyTorch tensor
- **Normalization:** CIFAKE statistics (no augmentation)

**Rationale:** Aggressive augmentation prevents overfitting on limited 32×32 images while preserving dataset authenticity through diverse learned transformations.

---

## 🏗️ Model Architecture

### Custom CNN (MyTwoCentCNN)

A lightweight, efficient architecture for 32×32 CIFAKE images:

| Block | Input Shape | Output Shape | Components |
|-------|-------------|------|------------|
| **Conv Block 1** | 3×32×32 | 32×16×16 | Conv(3→32) + BN + ReLU + Conv(32→32) + BN + ReLU + MaxPool(2×2) |
| **Conv Block 2** | 32×16×16 | 64×8×8 | Conv(32→64) + BN + ReLU + Conv(64→64) + BN + ReLU + MaxPool(2×2) |
| **Conv Block 3** | 64×8×8 | 128×4×4 | Conv(64→128) + BN + ReLU + Conv(128→128) + BN + ReLU + MaxPool(2×2) |
| **Global Avg Pool** | 128×4×4 | 128 | AdaptiveAvgPool2d((1,1)) |
| **Classifier** | 128 | 2 | Flatten + Dropout(0.5) + Linear(128→256) + ReLU + Dropout(0.3) + Linear(256→2) |

**Design Decisions:**
- **Batch Normalization:** Stabilizes training, reduces internal covariate shift
- **Adaptive Avg Pooling:** Handles variable spatial dimensions, prevents hardcoding
- **Dropout (0.5 → 0.3):** Progressive regularization to combat overfitting
- **ReLU Activation:** Non-linearity introducing model capacity
- **No Bias in Conv:** Batch normalization makes bias redundant

**Parameter Count:**
- Total Parameters: ~1.2M
- Trainable Parameters: ~1.2M

---

### ResNet18 Fine-tuning (ResNet18CIFAKE)

Transfer learning leveraging ImageNet pre-trained weights:

| Component | Input Shape | Output Shape | Modifications for CIFAKE |
|-----------|-------------|------|----------|
| **Modified Stem** | 3×32×32 | 64×32×32 | `Conv(k=3, s=1)` instead of `k=7, s=2` |
| **MaxPool** | 64×32×32 | 64×32×32 | Replaced with `Identity()` (preserve spatial dims) |
| **Residual Blocks 1-4** | — | 512×4×4 | Standard ResNet18 architecture (2 BasicBlocks each) |
| **Global Avg Pool** | 512×4×4 | 512 | AdaptiveAvgPool2d((1,1)) |
| **Classifier** | 512 | 2 | Modified `FC(512→2)` for binary classification |

**Design Decisions:**
- **Pretrained Weights:** ImageNet1K_V1 for feature extraction
- **Stride=1 in First Conv:** Small image size (32×32) incompatible with stride=2
- **Remove MaxPool:** Prevent excessive spatial reduction
- **Fine-tune Full Network:** All parameters trainable for task adaptation

**Parameter Count:** ~11.2M

---

## ⚙️ Training & Optimization

### Loss Function
```python
nn.CrossEntropyLoss(weight=[1.0, 1.2], label_smoothing=0.1)
```

**Components:**
- **Class Weighting:** [1.0, 1.2] emphasizes AI-generated class (minority/harder)
- **Label Smoothing (0.1):** Regularization preventing overconfidence
  - Softens one-hot labels: `y_smooth = (1 - ε)·y + ε·(1/K)`
  - Reduces overfitting to hard labels

### Optimizer Configuration
```python
AdamW(lr=1e-3, weight_decay=5e-4)
```

**Parameters:**
- **Learning Rate (1e-3):** Moderate step size for stable convergence
- **Weight Decay (5e-4):** L2 regularization for feature generalization
- **AdamW Variant:** Decoupled weight decay (important for fine-tuning)

### Learning Rate Scheduler
```python
CosineAnnealingLR(T_max=60 epochs)
```

**Strategy:** Cosine annealing smoothly decreases LR from 1e-3 → near-zero, allowing fine-tuning of learned features at later epochs.

### Training Configuration
- **Epochs:** 60
- **Batch Size:** 256 (training), 128 (testing)
- **Precision:** Full precision (float32)
- **Device:** GPU (CUDA) / Apple Silicon (MPS) / CPU fallback
- **Reproducibility:** Fixed random seeds (torch.manual_seed(42))

### Training Procedure

For each epoch:
1. **Forward Pass:** Compute logits from mini-batch
2. **Loss Computation:** CrossEntropyLoss with label smoothing
3. **Backward Pass:** Compute gradients via autograd
4. **Optimizer Step:** Update parameters using AdamW
5. **Scheduler Step:** Adjust learning rate (CosineAnnealing)
6. **Checkpointing:** Save best model based on validation accuracy

---

## 📈 Evaluation Metrics

### Primary Metrics

1. **Overall Test Accuracy**
   - Definition: $ \text{Acc} = \frac{\text{# Correct}} {\text{# Total}} $
   - Used for model selection and reporting

2. **Per-Class Accuracy**
   - Separately computed for Real and AI-Generated classes
   - Identifies class imbalance or asymmetric model bias

3. **Classification Report**
   - Precision: $ \frac{TP}{TP+FP} $ (positive prediction accuracy)
   - Recall: $ \frac{TP}{TP+FN} $ (true positive coverage)
   - F1-Score: Harmonic mean of precision and recall

4. **Confusion Matrix**
   - 2×2 matrix visualizing True Positives, False Positives, True Negatives, False Negatives
   - Diagnostic tool for error analysis

### Model Selection Criterion
- **Best Model:** Checkpoint with highest validation accuracy
- **Saved Artifact:** `best_model.pth` (PyTorch state_dict)

---

## 📊 Results Analysis

### Training Dynamics

Tracked metrics across 60 epochs:
- **Training Loss:** Monotonic decrease (optimization convergence)
- **Training Accuracy:** Asymptotic increase toward near-100%
- **Validation Loss:** U-shaped curve (potential overfitting detection)
- **Validation Accuracy:** Plateau indicating generalization limit

### Visualizations

1. **Training Curves:** Plot of loss and accuracy over epochs
   - Identifies overfitting (divergence of train/val curves)
   - Shows learning rate schedule effectiveness

2. **Per-Class Accuracy Bar Chart**
   - Compares performance between Real and AI-Generated classes
   - Highlights any detection bias

3. **Confusion Matrix Heatmap**
   - 2×2 matrix with counts and annotations
   - Reveals which class is more likely to be confused

4. **Misclassified Image Gallery**
   - 16 sample misclassifications with true/predicted labels
   - Confidence scores for predicted class
   - Useful for failure mode analysis

### Error Analysis

- **Misclassification Count:** Total errors on test set
- **Class-wise Error Rate:** 
  - Real image error: $ \frac{\text{Real classified as AI}}{\text{Total Real}} \times 100\% $
  - AI image error: $ \frac{\text{AI classified as Real}}{\text{Total AI}} \times 100\% $

---

## 🛠️ Technical Implementation Details

### Dependencies & Libraries

| Library | Purpose |
|---------|---------|
| `torch`, `torch.nn`, `torch.optim` | Deep learning framework, models, optimization |
| `torchvision` | Computer vision models, preprocessing, datasets |
| `kagglehub` | Dataset download and management |
| `numpy` | Numerical computations |
| `matplotlib`, `seaborn` | Visualization and plotting |
| `sklearn.metrics` | Classification metrics (confusion matrix, reports) |

### Hardware Acceleration

- **Automatic Device Selection:**
  - CUDA (NVIDIA GPU) → MPS (Apple Silicon) → CPU (fallback)
- **Memory Optimization:**
  - `pin_memory=True` in DataLoader for GPU transfers
  - `num_workers=2` for parallel data loading

### Code Quality Practices

1. **Reproducibility:** Fixed random seeds
2. **Gradient Management:** `optimizer.zero_grad()` before backprop
3. **Model State Management:** `.train()` and `.eval()` modes
4. **Memory Management:** `torch.no_grad()` for inference (no gradient accumulation)
5. **Distributed Computing Ready:** Potential for DataParallel/DistributedDataParallel

---

## 🔍 Model Architecture Comparison

### Custom CNN vs ResNet18

| Criterion | Custom CNN | ResNet18 |
|-----------|-----------|---------|
| **Parameters** | ~1.2M | ~11.2M |
| **Compute Cost** | Low | High |
| **Training Speed** | Fast | Slower |
| **Transfer Learning** | None | ImageNet pre-trained |
| **Accuracy Potential** | Moderate | High (likely) |
| **Interpretability** | Higher | Lower (deeper) |
| **Data Efficiency** | Requires more data | Better with limited data |

### Recommended Choice
- **Custom CNN:** Resource-constrained environments, research prototyping
- **ResNet18:** Production systems, competitive performance, leverages ImageNet knowledge

---

## 📦 Visualization Outputs

### Generated Artifacts
1. `training_curves.png` - Loss and accuracy evolution
2. `confusion_matrix.png` - Per-class prediction analysis
3. `best_model.pth` - Best checkpoint for inference

These artifacts enable:
- Training validation and hyperparameter debugging
- Model performance documentation
- Model deployment (weight reuse)

---

## 🚀 Quick Start

### Environment Setup
```bash
pip install torch torchvision kagglehub numpy matplotlib seaborn scikit-learn
```

### Execution Steps
1. Run cells sequentially (dependencies on prior state)
2. Install CIFAKE dataset via KaggleHub
3. Train model for 60 epochs (monitor validation accuracy)
4. Evaluate on test set and visualize results
5. Save best model for inference

### Code Reusability
- `MyTwoCentCNN` class: Directly usable for other image classification tasks
- `ResNet18CIFAKE` class: Adaptable to different binary classification problems
- `train_epoch()` / `eval_epoch()` functions: Generic training loop components
- Hyperparameter names clearly parameterized for experimentation

---

## 💡 Future Improvements

### Short-term Enhancements
1. **Ensemble Methods:** Combine multiple models for robustness
2. **Data Augmentation:** Rotate, zoom, color jitter for distribution shift
3. **Hyperparameter Tuning:** AutoML for learning rate, batch size, regularization
4. **Cross-validation:** K-fold evaluation for stability metrics

### Long-term Research Directions
1. **Multi-generation Support:** Detect images from specific generators (GAN vs Diffusion)
2. **Robustness Testing:** Adversarial attacks, compression artifacts
3. **Interpretability:** Grad-CAM, attention maps understanding decision boundaries
4. **Model Compression:** Quantization, pruning for edge deployment
5. **Dataset Expansion:** Include diverse generators and post-processing pipelines

---

## ✅ Conclusion

This project successfully demonstrates:

✅ **Deep Learning Implementation:** Full training pipeline from data loading to evaluation  
✅ **Data Engineering:** Augmentation strategies and preprocessing best practices  
✅ **Model Design:** Both custom architecture and transfer learning approaches  
✅ **Optimization:** Modern optimizers, schedulers, and regularization techniques  
✅ **Evaluation Rigor:** Comprehensive metrics beyond raw accuracy  
✅ **Reproducibility:** Fixed seeds, saved checkpoints, documented procedures  

The notebook provides a solid foundation for binary image classification and can be extended to multi-class generation source detection or cross-domain generalization studies.

---

## 📐 Appendix: Key Formulas

### Cross-Entropy Loss (with Label Smoothing)
$$\mathcal{L} = -\sum_{i=1}^{K} y_i^{smooth} \log(p_i)$$
where $y_i^{smooth} = (1-\epsilon) y_i + \frac{\epsilon}{K}$

### Cosine Annealing Learning Rate
$$\eta_t = \eta_{min} + \frac{1}{2}(\eta_{max} - \eta_{min})\left(1 + \cos\left(\frac{t\pi}{T}\right)\right)$$

### Classification Metrics
- **Accuracy:** $\frac{TP + TN}{TP + TN + FP + FN}$
- **Precision:** $\frac{TP}{TP + FP}$
- **Recall:** $\frac{TP}{TP + FN}$
- **F1-Score:** $2 \cdot \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$

---

## 📄 License

This project is provided as-is for educational and research purposes.

**Report Status:** Complete  
**Last Updated:** April 19, 2026
