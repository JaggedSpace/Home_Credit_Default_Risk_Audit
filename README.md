# Home Credit Default Risk Audit

Banks need algorithms to predict how likely a client will default on a loan. Unfortunately, there are many hidden ways for these machine learning models to discriminate. This is an audit of a well-performing Kaggle competition submission to see if it discriminates against certain demographics.

## About

This repository contains a Jupyter notebook that implements and audits a loan default prediction model using XGBoost. The model is forked from [this Kaggle submission](https://www.kaggle.com/jsaguiar/updated-0-792-lb-lightgbm-with-simple-features) and adapted for fairness auditing.

## Model Details

- **Algorithm**: XGBoost Classifier
- **Task**: Binary classification for loan default prediction
- **Method**: K-fold cross-validation (10 folds, stratified)
- **Features**: 773 engineered features from multiple data sources

## Requirements

See `requirements.txt` for Python dependencies. Install with:

```bash
pip install -r requirements.txt
```

### macOS Users

If you encounter XGBoost errors about `libomp.dylib`, install OpenMP:

```bash
brew install libomp
```

## Dataset

This project uses the [Home Credit Default Risk dataset](https://www.kaggle.com/c/home-credit-default-risk/data) from Kaggle.

**Note**: The dataset files are not included in this repository due to size. You must download them from Kaggle and place them in an `input/` folder:

- `application_train.csv`
- `application_test.csv`
- `bureau.csv`
- `bureau_balance.csv`
- `previous_application.csv`
- `POS_CASH_balance.csv`
- `installments_payments.csv`
- `credit_card_balance.csv`

## Usage

1. Download the dataset from Kaggle and place files in `input/` folder
2. Open `notebook.ipynb` in Jupyter
3. Run all cells (Cell → Run All)
4. The notebook will:
   - Preprocess all data sources
   - Train the XGBoost model (~30-60 minutes for full 10-fold CV)
   - Generate predictions for the test set
   - Create analysis visualizations

## Output Files

The following files are generated when running the notebook (excluded from git):

- `submission_kernel02_xgb.csv` - Test set predictions for submission
- `xgb_oof_preds_1.npy` - Out-of-fold training predictions
- `xgb_sub_preds_1.npy` - Test set predictions (numpy array)
- `individual_default_probabilities.csv` - Individual predictions analysis

## Structure

- `notebook.ipynb` - Main notebook with model training and analysis
- `requirements.txt` - Python dependencies
- `.gitignore` - Excludes large data files and generated outputs

## Notes

- Training time: ~30-60 minutes for full 10-fold cross-validation
- Model uses stratified K-fold to maintain target distribution
- All preprocessing functions are based on the original Kaggle submission

