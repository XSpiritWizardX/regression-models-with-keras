# Regression Models with Keras — Project Guide

[Documentation index](README.md) | English | [한국어](project-guide.ko.md) | [日本語](project-guide.ja.md)

## 1. Project overview

This project predicts concrete compressive strength with TensorFlow and Keras. It began as an IBM/CognitiveClass deep-learning exercise and was converted from a notebook-style walkthrough into a reusable Python command-line project.

## 2. Dataset

The project uses the IBM CognitiveClass concrete-strength dataset.

### Predictors

- Cement
- Blast furnace slag
- Fly ash
- Water
- Superplasticizer
- Coarse aggregate
- Fine aggregate
- Age

### Target

- Concrete compressive strength

Both models use the same random split (seed 42). Only training rows determine the mean and standard deviation used to scale both partitions. Compare validation MSE at the same epoch. Lower values indicate smaller squared errors.

## 3. Model architecture

The project exposes two feed-forward regression architectures.

### Base model

```text
8 inputs
  -> Dense(50, ReLU)
  -> Dense(50, ReLU)
  -> Dense(1)
```

### Deep model

```text
8 inputs
  -> Dense(50, ReLU)
  -> Dense(50, ReLU)
  -> Dense(50, ReLU)
  -> Dense(50, ReLU)
  -> Dense(50, ReLU)
  -> Dense(1)
```

Both models use:

- TensorFlow/Keras `Sequential`
- ReLU hidden-layer activation
- one linear output neuron for continuous regression
- Adam optimizer
- mean squared error (MSE) loss

The architecture is parameterized through `build_model()`, allowing model depth to change without rewriting the training pipeline.

## 4. Local setup

```bash
pipenv install -r requirements.txt
```

### Train the base model

```bash
pipenv run python regression_models.py --model base --epochs 100 --val-split 0.3
```

### Train the deep model

```bash
pipenv run python regression_models.py --model deep --epochs 100 --val-split 0.3
```

### Set a batch size

```bash
pipenv run python regression_models.py --batch-size 32
```

### Generate visualizations

```bash
pipenv run python visualize_data.py --output-dir figures
```

The visualization script generates histograms, a correlation heatmap, and predictor-versus-strength scatter plots.
