# Dataset

This project uses the CTF4Science Lorenz Official DS dataset, published by dynamics-ai on Kaggle.

## Dataset source

- **Publisher:** dynamics-ai
- **Platform:** Kaggle
- **Dataset:** CTF4Science Lorenz Official DS
- **URL:** https://www.kaggle.com/datasets/dynamics-ai/ctf4science-lorenz-official-ds

## Download instructions

Download the dataset from the original Kaggle page and place `X1train.csv` in this directory.

Alternatively, the dataset can be downloaded programmatically using KaggleHub.

Install KaggleHub:

```bash
pip install kagglehub
```

Download the dataset:

```python
import kagglehub

path = kagglehub.dataset_download(
    "dynamics-ai/ctf4science-lorenz-official-ds"
)

print("Path to dataset files:", path)
```

Locate `X1train.csv` in the downloaded dataset and copy it into this directory.

## Licensing and attribution

The original dataset is not redistributed with this repository. All dataset usage is subject to the licensing terms specified by the original publisher on Kaggle.