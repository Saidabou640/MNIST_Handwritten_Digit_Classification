# MNIST Handwritten Digit Classification Using CNN

## 1. Project Overview

This project implements a Convolutional Neural Network (CNN) using PyTorch to classify handwritten digits from the MNIST dataset. The goal is to train a model that can recognize digits from 0 to 9 and evaluate its performance on unseen test images.

Two experiments were conducted to investigate the effect of changing the number of convolutional filters.

## 2. Dataset

The project uses the MNIST handwritten digit dataset.

- Training images: 60,000
- Testing images: 10,000
- Image dimensions: 28 × 28 pixels
- Number of classes: 10 (digits 0–9)
- Input channels: 1 (grayscale)

Images are converted into PyTorch tensors using `transforms.ToTensor()`.

## 3. CNN Architecture

The model consists of:

1. Convolutional layer
2. ReLU activation function
3. Max pooling layer
4. Flatten operation
5. Fully connected layer with 128 neurons
6. ReLU activation function
7. Output layer with 10 neurons

The output layer produces scores for the ten digit classes.

## 4. Experimental Setup

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Device | CPU |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Cross-Entropy Loss |
| Batch size | 64 |
| Number of epochs | 5 |

## 5. Experiments and Results

### Experiment 1: Baseline Model

The baseline CNN uses 16 convolutional filters.

- Trainable parameters: 402,986
- Final training accuracy: 98.90%
- Test accuracy: 98.46%
- Test loss: 0.0470

### Experiment 2: Ablation Study

In the second experiment, the number of convolutional filters was increased from 16 to 32. The other training settings remained unchanged.

- Trainable parameters: 804,554
- Final training accuracy: 99.10%
- Test accuracy: 98.49%
- Test loss: 0.0462

### Performance Comparison

| Metric | Baseline (16 filters) | Ablation (32 filters) |
|---|---:|---:|
| Training accuracy | 98.90% | 99.10% |
| Test accuracy | 98.46% | 98.49% |
| Test loss | 0.0470 | 0.0462 |
| Trainable parameters | 402,986 | 804,554 |

## 6. Discussion

Increasing the number of convolutional filters from 16 to 32 resulted in a small improvement in test accuracy, from 98.46% to 98.49%. The test loss also decreased slightly.

However, the number of trainable parameters approximately doubled. This indicates that the larger model required more parameters while providing only a marginal improvement in performance.

## 7. Conclusion

The experiments demonstrate that a CNN can achieve high accuracy on the MNIST handwritten digit classification task. Both models performed well, with test accuracy above 98%.

The 32-filter model achieved slightly better results, but the improvement was small compared with the increase in model complexity. Therefore, the baseline model provides a more parameter-efficient solution in these experiments.

## 8. Project Files

- `mnist_cnn.py`: Python implementation of the CNN and training/evaluation procedures.
- `baseline_model.pth`: Saved baseline model with 16 convolutional filters.
- `ablation_model_32_filters.pth`: Saved model with 32 convolutional filters.
- `data/`: MNIST dataset files.

## 9. How to Run

Install the required packages:

```bash
pip install torch torchvision
```

Run the Python script:

```bash
python mnist_cnn.py
```

The script downloads the MNIST dataset if it is not already available and trains and evaluates the CNN model.