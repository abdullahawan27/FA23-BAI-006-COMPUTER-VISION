# Lab 13: Vision Transformer (ViT) vs. CNN
## Inductive Bias, Patch Shuffling & Self-Attention Dynamics

**Course:** Deep Learning & Computer Vision Laboratory  
**Registration Number:** FA23-BAI-006  
**Personal Digits:** d1 = 3, d2 = 6  
**Random Seed:** 36  
**Framework:** Python and PyTorch  
**Platform:** Google Colab  

---

# 1. Introduction

This laboratory investigates the differences between Convolutional Neural Networks (CNNs) and Vision Transformers (ViTs) for image classification.

The main objective is to implement both architectures, train them on a small subset of the CIFAR-10 dataset, and compare their performance under normal and spatially corrupted image conditions.

The experiment also investigates how CNNs and ViTs use spatial information when recognizing objects.

Two models are implemented:

1. **Model A – Standard CNN:** A three-layer convolutional neural network.
2. **Model B – Mini-ViT:** A compact Vision Transformer that divides images into patches and uses self-attention to process them.

Both models are trained on original images and evaluated on:
- Original test images.
- Patch-shuffled test images.

The results are compared using trainable parameters, training time, classification accuracy, and accuracy drop.

# 2. Objectives

The main objectives of this laboratory are:

- Understand the architecture of CNNs and Vision Transformers.
- Implement a three-layer CNN using PyTorch.
- Implement a Mini-ViT using Transformer Encoder blocks.
- Understand image patch extraction and linear projection.
- Understand positional embeddings and self-attention.
- Train both models on the CIFAR-10 dataset.
- Evaluate both models on original test images.
- Create a corrupted test dataset using patch shuffling.
- Compare the performance of CNN and ViT.
- Investigate the role of spatial information in image classification.
- Understand inductive biases in CNNs and Vision Transformers.

# 3. Personalization and Random Seed

According to the assignment's personalization rule, the last two non-zero digits of the university registration number are selected.

**Registration Number:** FA23-BAI-006

The final digit is zero, so it is replaced with 3.

Therefore:

- d1 = 3
- d2 = 6

The random seed is calculated using:

Random Seed = (d1 × 10) + d2

Random Seed = (3 × 10) + 6

**Random Seed = 36**

This seed is used for reproducibility in Python, NumPy, and PyTorch.

# 4. Dataset Description

## CIFAR-10 Dataset

The CIFAR-10 dataset is used for image classification.

It contains 60,000 color images divided into 10 different classes.

Each image has:
- Image width: 32 pixels
- Image height: 32 pixels
- Color channels: 3 (RGB)
- Image size: 32 × 32 × 3

## Selected Classes

The experiment uses four classes from CIFAR-10:

1. Airplane
2. Automobile
3. Bird
4. Cat

The original dataset is filtered to select only these four classes.

## Dataset Distribution

| Dataset | Images per Class | Total Images |
|---|---:|---:|
| Training | 500 | 2,000 |
| Testing | 125 | 500 |
| **Total** | **625** | **2,500** |

The dataset is balanced, meaning every selected class has an equal number of images.

## Dataset Preprocessing

The following preprocessing operations are performed:

1. Load CIFAR-10 images.
2. Select the four required classes.
3. Select 500 training images per class.
4. Select 125 testing images per class.
5. Convert images into PyTorch tensors.
6. Normalize image channels using CIFAR-10 mean and standard deviation.

Normalization helps provide consistent input values during model training.

# 5. Technologies and Libraries

The following libraries are used:

| Library | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Building and training deep learning models |
| Torchvision | Loading the CIFAR-10 dataset |
| NumPy | Numerical operations and random sampling |
| Pandas | Creating the results comparison table |
| Matplotlib | Displaying images and performance graphs |
| Time | Measuring training duration |
| Random | Controlling random operations |

# 6. Part 1: Coding & Empirical Comparison

Part 1 implements both models and evaluates their classification performance.

## Task 1: Model Configuration and Personal Seed

The experiment uses the personalized random seed of 36.

Two architectures are implemented.

### Model A: Standard CNN

The CNN contains three convolutional layers.

Its architecture is:

**Input Image → Convolution → ReLU → Max Pooling → Convolution → ReLU → Max Pooling → Convolution → ReLU → Max Pooling → Classification Head**

The configuration is:

| Layer | Output Channels | Operation |
|---|---:|---|
| Input | 3 | RGB image |
| Conv Layer 1 | 32 | Conv2D + ReLU + MaxPool |
| Conv Layer 2 | 64 | Conv2D + ReLU + MaxPool |
| Conv Layer 3 | 128 | Conv2D + ReLU + MaxPool |
| Pooling | 128 | Adaptive Average Pooling |
| Output | 4 | Linear Classification |

### CNN Components

**Convolutional Layer:**

Extracts visual features such as edges, textures, patterns, and shapes from images.

**ReLU Activation:**

Introduces non-linearity into the network and helps it learn complex patterns.

**Max Pooling:**

Reduces the spatial dimensions of feature maps while retaining important features.

**Adaptive Average Pooling:**

Converts the feature maps into a fixed-size representation.

**Linear Classification Head:**

Produces four output scores corresponding to the four CIFAR-10 classes.

## Model B: Mini-ViT

The Mini-ViT is a simplified Vision Transformer architecture.

Instead of processing an image through convolutional filters, it divides the image into smaller patches.

### ViT Configuration

| Parameter | Value |
|---|---:|
| Input Image Size | 32 × 32 |
| Patch Size | 4 × 4 |
| Number of Patches | 64 |
| Embedding Dimension | 32 |
| Transformer Encoder Blocks | 2 |
| Attention Heads | 2 |
| Number of Classes | 4 |

### Patch Extraction

Each image is divided into non-overlapping 4 × 4 patches.

The number of patches is:

Number of Patches = (Image Size / Patch Size)²

= (32 / 4)²

= 8 × 8

**Total Patches = 64**

Each patch contains:

4 × 4 × 3 = 48 values.

### Linear Projection

Every flattened patch is passed through a linear projection layer.

The projection converts each 48-dimensional patch into a 32-dimensional embedding.

### Class Token

A learnable classification token, known as the CLS token, is added before the patch tokens.

It collects information from the patch representations and is used for final classification.

### Positional Embeddings

Positional embeddings provide information about the original location of each image patch.

They help the Transformer understand the spatial arrangement of image patches.

### Transformer Encoder

The Mini-ViT contains two Transformer Encoder blocks.

Each block uses:
- Multi-Head Self-Attention.
- Feed-Forward Neural Network.
- Layer Normalization.
- Residual connections.

The attention mechanism allows the model to learn relationships between different image patches.

### Classification Head

The encoded CLS token is passed through a normalization layer and a linear classification layer.

The final output contains four class scores.

# 7. Training Configuration

Both models are trained using the same training dataset and training configuration.

| Parameter | Value |
|---|---|
| Dataset | CIFAR-10 |
| Training Images | 2,000 |
| Testing Images | 500 |
| Epochs | 10 |
| Batch Size | 64 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | CrossEntropyLoss |
| Random Seed | 36 |
| Device | CUDA GPU if available, otherwise CPU |

## Training Process

The training process includes:

1. Load a batch of training images.
2. Pass the images through the model.
3. Generate class predictions.
4. Calculate classification loss using CrossEntropyLoss.
5. Calculate gradients using backpropagation.
6. Update model weights using Adam optimizer.
7. Repeat the process for all batches.
8. Continue for 10 epochs.

Both models are trained independently on the original, unshuffled training images.

# 8. Task 2: Controlled Experiment – Normal vs. Patch-Shuffled Evaluation

After training, both models are evaluated on two different test datasets.

## Test Set 1: Original Images

The original 500 test images are passed directly to the trained models.

This measures the classification performance under normal image conditions.

## Test Set 2: Patch-Shuffled Images

A corrupted test dataset is created by dividing each image into a 4 × 4 grid.

The image dimensions are 32 × 32 pixels.

Each block has dimensions:

32 / 4 = 8 pixels

Therefore, every image contains:

4 × 4 = 16 spatial blocks.

The positions of these 16 blocks are randomly permuted.

The image is reconstructed using the shuffled blocks.

The original class label remains unchanged.

### Purpose of Patch Shuffling

Patch shuffling disrupts the spatial arrangement of an image.

For example, an airplane image may still contain all its original image regions, but those regions are now located in different positions.

This experiment helps investigate how CNNs and ViTs respond when spatial information is disrupted.

**Important:** Both models are trained only on original images. They are not retrained on patch-shuffled images.

# 9. Task 3: Model Evaluation

Both trained models are evaluated on:

1. Original test images.
2. Patch-shuffled test images.

The following measurements are collected.

## A. Total Trainable Parameters

Trainable parameters represent the weights and biases that can be updated during training.

The total number of trainable parameters is calculated by summing the parameters that require gradients.

## B. Training Time

Training time measures how long each model takes to complete all 10 training epochs.

The time is measured using Python's time module.

## C. Accuracy on Original Test Set

Original test accuracy measures the percentage of correctly classified original images.

Formula:

Accuracy = (Correct Predictions / Total Predictions) × 100

## D. Accuracy on Patch-Shuffled Test Set

This measures how accurately the trained models classify images after their spatial blocks have been rearranged.

## E. Accuracy Drop

Accuracy drop measures how much performance decreases after patch shuffling.

Formula:

Accuracy Drop = Original Accuracy − Shuffled Accuracy

A larger positive accuracy drop indicates greater sensitivity to the spatial corruption.

# 10. Required Results Table

The notebook automatically generates the required comparison table.

| Evaluation Metric | Model A (CNN) | Model B (Mini-ViT) |
|---|---|---|
| Total Trainable Parameters | Generated by notebook | Generated by notebook |
| Training Time (10 Epochs) | Generated by notebook | Generated by notebook |
| Accuracy on Original Test Set (%) | Generated by notebook | Generated by notebook |
| Accuracy on Patch-Shuffled Test Set (%) | Generated by notebook | Generated by notebook |
| Accuracy Drop (Δ%) | Generated by notebook | Generated by notebook |

**Note:** Actual numerical results must be obtained by running the notebook. They depend on the execution environment and training process.

# 11. Training Curves and Performance Visualization

The notebook generates visualizations to understand model performance.

## Training Loss Graph

The training loss graph displays the loss values of both models over 10 epochs.

A decreasing loss generally indicates that the model is learning from the training data.

## Training Accuracy Graph

The training accuracy graph shows how classification accuracy changes during training.

## Original vs. Patch-Shuffled Accuracy Graph

A comparison graph displays the accuracy of CNN and Mini-ViT on both test datasets.

This graph makes it easier to understand how patch shuffling affects each architecture.

# 12. Part 1: Experimental Discussion

The experiment investigates the relationship between spatial structure and image classification.

CNNs use local receptive fields and shared convolution filters. They learn local features such as edges and textures.

These local features can remain recognizable even when larger image blocks are rearranged.

Vision Transformers use self-attention to learn relationships between image patches. Their learned representations can depend on the spatial arrangement of patches.

Patch shuffling disrupts these relationships and may reduce classification accuracy.

The actual performance difference must be interpreted using the results generated by the notebook.

# 13. Part 2: Handwritten Analytical Trace

This section contains the mathematical calculations required by the assignment.

The personalized digits are:

d1 = 3

d2 = 6

## Task 1: Linear Projection and Positional Encoding

Given:

x1 = [3, 0]

x2 = [0, 6]

x3 = [1, 1]

Projection matrix:

E = [[1, 1], [2, 0]]

Using row-vector multiplication:

z1 = x1E

z1 = [3, 0] × [[1, 1], [2, 0]]

z1 = [3, 3]

Similarly:

z2 = [0, 6] × E

z2 = [12, 0]

And:

z3 = [1, 1] × E

z3 = [3, 1]

The CLS token is:

z0 = [1, 0]

Before adding positional embeddings:

Z = [[1, 0], [3, 3], [12, 0], [3, 1]]

Positional embedding matrix:

Epos = [[0, 0], [1, 0], [0, 1], [1, 1]]

Adding positional embeddings gives:

Z0 = [[1, 0], [4, 3], [12, 1], [4, 2]]

This is the final 4 × 2 encoder input matrix.

## Task 2: Scaled Self-Attention Score Matrix

Given:

WQ = I

WK = [[1, 0], [0, 0]]

The query matrix is:

Q = Z0 × WQ

Q = [[1, 0], [4, 3], [12, 1], [4, 2]]

The key matrix is:

K = Z0 × WK

K = [[1, 0], [4, 0], [12, 0], [4, 0]]

The attention score formula is:

S = QKᵀ / √2

The matrix multiplication gives:

QKᵀ =

[[1, 4, 12, 4],
 [4, 16, 48, 16],
 [12, 48, 144, 48],
 [4, 16, 48, 16]]

After dividing by √2 and rounding to two decimal places:

S =

[[0.71, 2.83, 8.49, 2.83],
 [2.83, 11.31, 33.94, 11.31],
 [8.49, 33.94, 101.82, 33.94],
 [2.83, 11.31, 33.94, 11.31]]

## Task 3: Positional Permutation Analysis

The positional embeddings of Patch 1 and Patch 2 are swapped.

New positional embedding matrix:

Epos' =

[[0, 0],
 [0, 1],
 [1, 0],
 [1, 1]]

The new encoder input matrix is:

Z0' =

[[1, 0],
 [3, 4],
 [13, 0],
 [4, 2]]

The new key matrix is:

K' =

[[1, 0],
 [3, 0],
 [13, 0],
 [4, 0]]

The CLS token query remains [1, 0].

Therefore, its new attention-score row is:

S'CLS = [1, 3, 13, 4] / √2

S'CLS = [0.71, 2.12, 9.19, 2.83]

### Explanation

Swapping positional embeddings changes the representations of Patch 1 and Patch 2. Their first embedding coordinates change from 4 and 12 to 3 and 13. Therefore, the CLS token's attention scores for those patches change from 2.83 and 8.49 to 2.12 and 9.19. The CLS query remains unchanged, but its relative attention preference across patches changes.

# 14. Part 3: Conceptual Analysis and Viva Defense

## Q1. The Inductive Bias Trap

**Question:** Why might one architecture suffer a larger accuracy drop on patch-shuffled images while CNNs continue to classify some images correctly?

**Answer:**

CNNs use local receptive fields and shared convolution filters.

They learn local features such as edges, textures, and small patterns. These local features can still be detected after image blocks are shuffled.

Vision Transformers use self-attention to learn relationships between image patches. They can learn global spatial relationships and object shapes.

Patch shuffling disrupts these learned spatial relationships, which may cause a larger accuracy drop in a ViT.

## Q2. Small-Data Regime Bottleneck

**Question:** Why does a ViT typically underperform a CNN when trained from scratch on only 2,000 images?

**Answer:**

Vision Transformers generally require more training data because they have fewer built-in assumptions about image structure.

With only 2,000 images, a ViT may not learn useful relationships between image patches effectively.

CNNs have two important built-in spatial inductive biases:

1. **Locality:** CNNs process nearby pixels together through local receptive fields.
2. **Translation Equivariance and Weight Sharing:** The same convolution filters are applied across different image locations, allowing the model to recognize similar features in different positions.

These properties help CNNs learn efficiently from smaller datasets.

## Q3. Ablating Positional Embeddings

**Question:** What mathematical property does a ViT without positional embeddings satisfy with respect to its input patches?

**Answer:**

Without positional embeddings, a standard ViT encoder is permutation-equivariant with respect to the input patch tokens.

This means that if the patch tokens are rearranged, the corresponding output tokens are rearranged in the same way.

With a CLS token and symmetric self-attention, the final classification prediction is permutation-invariant.

This means that changing only the order of image patches does not change the final classification result.

The model treats image patches as a set rather than relying on their sequence order.

It can still recognize texture-based patterns without explicit positional information.

## Q4. Quadratic Memory Scaling

**Question:** What happens to the number of patches and attention matrix entries when image resolution increases from 32 × 32 to 64 × 64 while keeping patch size fixed at 4 × 4?

### Original Image

Image size = 32 × 32

Patch size = 4 × 4

Number of patches:

(32 / 4)² = 8² = 64

Attention matrix entries:

64 × 64 = 4,096

### Increased Image Resolution

Image size = 64 × 64

Patch size = 4 × 4

Number of patches:

(64 / 4)² = 16² = 256

Attention matrix entries:

256 × 256 = 65,536

### Multiplicative Increase

Patch token increase:

256 / 64 = 4 times

Attention matrix increase:

65,536 / 4,096 = 16 times

**Final Answer:**

- Original patches: 64
- New patches: 256
- Patch token increase: 4 times
- Attention matrix entries increase: 16 times

Therefore, doubling image resolution while keeping patch size fixed creates four times as many patches and sixteen times as many attention matrix entries.

*Note: These calculations use patch tokens only, as in the assignment. If the CLS token is also counted, the exact matrix sizes are 65² and 257².*

# 15. Complete Workflow Summary

The complete laboratory follows these steps:

1. Extract personalized digits from the university registration number.
2. Calculate the random seed as 36.
3. Import the required Python and PyTorch libraries.
4. Download the CIFAR-10 dataset.
5. Select Airplane, Automobile, Bird, and Cat classes.
6. Prepare 2,000 training images and 500 test images.
7. Normalize the images.
8. Visualize sample images.
9. Implement the three-layer CNN.
10. Implement the Mini-ViT.
11. Configure the training parameters.
12. Train the CNN for 10 epochs.
13. Train the Mini-ViT for 10 epochs.
14. Create a patch-shuffled test dataset using a 4 × 4 grid.
15. Evaluate both models on original test images.
16. Evaluate both models on patch-shuffled test images.
17. Calculate trainable parameters.
18. Measure training time.
19. Calculate accuracy and accuracy drop.
20. Generate the required comparison table.
21. Generate training loss and accuracy graphs.
22. Complete the mathematical calculations in Part 2.
23. Answer all four conceptual questions in Part 3.

# 16. Conclusion

In this laboratory, a standard three-layer CNN and a Mini-ViT were implemented using Python and PyTorch.

Both models were trained on a balanced subset of four CIFAR-10 classes containing 2,000 training images and 500 testing images.

The trained models were evaluated on original images and images corrupted by randomly shuffling their 16 spatial blocks.

The experiment investigates how convolutional local receptive fields and Transformer self-attention respond differently when image spatial structure is disrupted.

The comparison uses trainable parameters, training time, original-test accuracy, shuffled-test accuracy, and accuracy drop.

The mathematical section demonstrates patch projection, positional encoding, scaled dot-product attention, and positional permutation.

Finally, the conceptual section explains CNN inductive biases, ViT behavior in small-data regimes, permutation properties without positional embeddings, and quadratic attention scaling.

**Overall, this laboratory provides practical and theoretical understanding of the differences between CNNs and Vision Transformers in computer vision.**

# 17. Submission Checklist

- [ ] Personal registration digits correctly applied.
- [ ] Random seed set to 36.
- [ ] CIFAR-10 dataset downloaded.
- [ ] Four required classes selected.
- [ ] 2,000 training images prepared.
- [ ] 500 test images prepared.
- [ ] Three-layer CNN implemented.
- [ ] Mini-ViT implemented.
- [ ] Patch size set to 4 × 4.
- [ ] Embedding dimension set to 32.
- [ ] Two Transformer Encoder blocks implemented.
- [ ] Two attention heads implemented.
- [ ] Both models trained for 10 epochs.
- [ ] Patch-shuffled test dataset created.
- [ ] Original and shuffled test evaluations completed.
- [ ] Trainable parameters calculated.
- [ ] Training times measured.
- [ ] Required comparison table generated.
- [ ] Training graphs generated.
- [ ] Part 2 handwritten calculations completed.
- [ ] All four Part 3 questions answered.
- [ ] Notebook and README.md prepared.

---

**End of Lab 13 – Vision Transformer (ViT) vs. CNN**