# Plant Disease Local App

This folder contains a local inference pipeline and a Streamlit app for the Kaggle ResNet9 plant disease notebook.

## What you need

1. A trained model file named `plant-disease-model.pth` in this folder.
2. The Kaggle dataset unpacked under `input/new-plant-diseases-dataset/...` so class names can be read automatically.

## Save the trained model from the notebook

Run this in the notebook after training:

```python
torch.save(model.state_dict(), "plant-disease-model.pth")
```

If you want the full pickled model instead:

```python
torch.save(model, "plant-disease-model.pth")
```

## Create a reusable labels file once

If your dataset is already present locally, create `class_names.txt` so the app does not depend on the dataset folder later:

```bash
python -c "from plant_disease_model import save_class_names; save_class_names(r'input/new-plant-diseases-dataset/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)/train')"
```

## Run a quick local prediction

```bash
python predict_cli.py path\to\leaf.jpg
```

## Run the app

```bash
streamlit run app.py
```

## Kaggle CLI download reminder

If you still need the dataset locally:

```bash
python -m kaggle kernels pull atharvaingle/plant-disease-classification-resnet-99-2
```

Then download the dataset slug shown in the kernel Data tab and unzip it into `input/`.
