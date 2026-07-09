# Banknote Classifier

A simple neural network built with TensorFlow/Keras that classifies banknotes as **genuine** or **counterfeit**, based on statistical features extracted from images of the notes.

This project follows along with **CS50's Introduction to Artificial Intelligence with Python — Lecture 5: Neural Networks** (Harvard, 2020).

## What it does

- Reads 1,372 banknote samples from `banknotes.csv`
- Each sample has 4 numeric features: **variance**, **skewness**, **curtosis**, and **entropy** of the note's image
- Splits the data: 60% for training, 40% for testing (never seen during training)
- Builds a small neural network:
  - 1 hidden layer, 8 units, ReLU activation
  - 1 output unit, sigmoid activation (outputs probability of being counterfeit)
- Trains for 20 epochs using the Adam optimizer and binary cross-entropy loss
- Evaluates final accuracy on the held-out test set

## Result

On the test set (data the model never saw during training), the model reached:

```
Accuracy: ~97.6%
Loss: ~0.12
```

## How to run it

```bash
pip install -r requirements.txt
python banknotes.py
```

## Files

| File | Description |
|---|---|
| `banknotes.py` | Main script: loads data, builds and trains the model, evaluates it |
| `banknotes.csv` | Dataset — banknote measurements and labels |
| `requirements.txt` | Python dependencies (tensorflow, scikit-learn, numpy) |

## What I learned

This project demonstrates the core building blocks of a neural network:
- Preparing and splitting labeled data for supervised learning
- Defining a network architecture (input, hidden, output layers)
- Training a model through repeated passes (epochs) over the data, where weights are adjusted to reduce prediction error
- Evaluating generalization using a held-out test set, rather than just training accuracy

## Credit

Dataset and original exercise from Harvard's **CS50 AI** course (cs50.harvard.edu/ai).
