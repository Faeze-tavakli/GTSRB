# GTSRB Traffic Sign Classification

## About the Project

This project focuses on implementing, training, and evaluating different Deep Learning architectures using the GTSRB dataset and PyTorch.

The main objective is to explore different Convolutional Neural Network (CNN) architectures, understand their structures, and compare their performance on a traffic sign classification task.

## Dataset

The German Traffic Sign Recognition Benchmark (GTSRB) dataset consists of more than 50,000 traffic sign images divided into 43 different classes.

The dataset is divided into three subsets:

- Training Set
- Validation Set
- Test Set

The images are resized and normalized before being fed into the neural networks.

The dataset is loaded using Torchvision.

## Implemented Architectures

The following deep learning architectures have been implemented and trained:

- AlexNet
- ResNet

Each architecture was trained and evaluated on the GTSRB dataset.

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib

## Results

The performance of the implemented architectures is compared below:

| Architecture | Test Accuracy |
|---|---:|
| AlexNet | ~92% |
| ResNet | **97.50%** |

The best test accuracy achieved in this project was **97.50%**, obtained using the ResNet architecture.

## Purpose

This project was developed to gain practical experience with Deep Learning, understand different CNN architectures, and evaluate their performance on traffic sign classification tasks.