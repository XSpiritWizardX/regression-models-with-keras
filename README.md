# Predicting concrete compressive strength with Keras

Does a deeper neural network improve predictions of concrete strength? This project compares two TensorFlow/Keras regression models using the same data split, training budget, and optimizer.

## Setup

Use Python 3.11 and Pipenv. From the repository root, install the requirements with Pipenv.

```bash
pipenv install -r requirements.txt
```

The project uses TensorFlow CPU 2.17.0, NumPy, pandas, and Matplotlib.

## Dataset

The [IBM Cognitive Class concrete dataset](https://s3-api.us-geo.objectstorage.softlayer.net/cf-courses-data/CognitiveClass/DL0101EN/labs/data/concrete_data.csv) comes from the DL0101EN deep learning exercise. Each row describes a concrete mix using cement, blast furnace slag, fly ash, water, superplasticizer, coarse aggregate, fine aggregate, and age. The prediction target is `Strength`.

Both scripts download the CSV by default. For offline use, append `--data-url ./concrete_data.csv` to each command.


## Compare the models

```bash
pipenv run python regression_models.py --model base --epochs 100 --batch-size 32 --val-split 0.3 --seed 42
pipenv run python regression_models.py --model deep --epochs 100 --batch-size 32 --val-split 0.3 --seed 42
```

| Model | Hidden layers | Units per layer | Activation |
| --- | ---: | ---: | --- |
| Base | 2 | 50 | ReLU |
| Deep | 5 | 50 | ReLU |

Both networks have eight inputs and one linear output. Adam minimizes mean squared error (MSE). The seed fixes the random split so both models train on the same 70% of rows. The script standardizes both partitions using the training means and standard 


## Explore the data

```bash
pipenv run python visualize_data.py --output-dir figures
```

The script saves histograms, a correlation heatmap, and scatter plots of each predictor against strength in `figures/`.

## Project guides

[English](docs/project-guide.en.md) · [한국어](docs/project-guide.ko.md) · [日本語](docs/project-guide.ja.md)
