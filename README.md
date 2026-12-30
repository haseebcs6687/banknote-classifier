# Banknote Classifier

A simple neural network built with TensorFlow/Keras that classifies banknotes as **genuine** or **counterfeit**, based on statistical features extracted from images of the notes.

This project follows along with **CS50's Introduction to Artificial Intelligence with Python — Lecture 5: Neural Networks** (Harvard, 2020).

## What it does

- Reads 1,372 banknote samples from `banknotes.csv`
- Each sample has 4 numeric features: **variance**, **skewness**, **curtosis**, and **entropy** of the note's image
- Splits the data: 60% for training, 40% for testing (never seen during training)
- Builds a small neural network:
  - 1 hidden layer, 8 units, ReLU activation
  - 1 output unit, sigmoid activation (outputs the probability that the note is genuine)
- Trains for 20 epochs using the Adam optimizer and binary cross-entropy loss
- Evaluates final accuracy on the held-out test set

## Result

Accuracy on the test set over 10 runs, each with a new random split and new starting weights (TensorFlow 2.22, CPU):

| Mean | Median | Lowest | Highest |
|---|---|---|---|
| 96.9% | 97.7% | 89.3% | 100.0% |

The script sets no random seed, so a single run can land anywhere in this range. The data also contains 24 duplicate rows, so a few test samples may also appear in the training set.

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

`banknotes.py` is based on the lecture example [`banknotes/banknotes.py`](https://cdn.cs50.net/ai/2020/spring/lectures/5/src5/banknotes/banknotes.py) by CS50 AI (Brian Yu and David J. Malan, Harvard), and `banknotes.csv` is the data file from the same lecture. My changes: the data is converted to NumPy arrays, and the input shape is declared in its own `Input` layer, so that it runs on current Keras versions.

CS50 AI material is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), which also applies to this code.
