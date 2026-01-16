# Titanic Survival Prediction Using Neural Network

A machine learning project that trains a simple neural network (Scikit-learn `MLPClassifier`) to predict whether a passenger survived the Titanic.

## Files

- `main.py` — loads the dataset, preprocesses features, trains a neural network, prints metrics, and generates plots.
- `titanic_dataset.csv` — dataset used for training/testing.
- `neural_network_results.png` — combined performance plots (confusion matrix, accuracy, ROC curve, loss curve).
- `feature_importance.png` — approximate feature importance based on first-layer weights.

## Requirements

- Python 3.9+
- Packages:
  - `pandas`
  - `numpy`
  - `matplotlib`
  - `seaborn`
  - `scikit-learn`

Install dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## How to run

From the project folder:

```bash
python main.py
```

The script will:

- Load `titanic_dataset.csv`
- Fill missing values and encode categorical columns
- Split into train/test sets
- Scale features
- Train an `MLPClassifier`
- Print metrics (accuracy + classification report)
- Save plots to `neural_network_results.png` and `feature_importance.png`

## Output

You should see:

- Console metrics including train/test accuracy and a classification report
- Plots displayed in a window (depending on your environment)
- PNG files saved in the project directory

## Notes

- This is a simple baseline model meant for learning.
- You can improve results by tuning the network size, regularization (`alpha`), or trying different features.
