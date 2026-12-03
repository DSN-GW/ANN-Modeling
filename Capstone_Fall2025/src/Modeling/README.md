# Configurable XGBoost models: feature families × 3 FSR strategies

This package refactors your uploaded scripts. All configured models share one master data table and training implementation. Results are isolated by model ID.

## Install / layout

Rename this folder to `Modeling` and place it inside your project root:

```
project_root/
  Modeling/
    __init__.py
    model_config.py
    data_preprocessor.py
    data_splitter.py
    train.py
    predict.py
    ...
  data/
    Data_v8-1/
      LLM data_aggregate.csv
  Results/
```

**Before running:** Edit `FEATURE_SETS` in `Modeling/model_config.py`. Feature sets 1 and 2 are **examples based on your uploaded scripts**, not confirmed definitions of Feature Set X and Y. Adjust `MASTER_FILE` if your master data lives elsewhere.

Install dependencies (in your environment):

```bash
pip install pandas numpy scikit-learn xgboost joblib matplotlib shap lime nltk textblob textstat
```

## Run

From `project_root`:

```bash
python -m Modeling.train --preprocess   # preprocess master once; train all configured models
python -m Modeling.train                # use cached master; train all configured models
python -m Modeling.train --model 2-3    # train only one combination
python -m Modeling.predict --model 1-2 --data path/to/preprocessed_test.csv
python -m Modeling.visualization
```

Results: `Results/FSR_Experiments/<model_id>/`; timestamped combined CSV: `Results/FSR_Experiments/model_comparison_YYYYMMDD_HHMMSS.csv`.

Example explanation calls:

```python
import pandas as pd
from Modeling.model_config import model_dir
from Modeling.shap_explain import explain_global as shap_global
from Modeling.lime_explain import explain_local as lime_local
from Modeling.data_splitter import create_data_splits
from Modeling.data_preprocessor import load_master_data

df = load_master_data()
splits, _ = create_data_splits(df)
train_1_2, test_1_2 = splits["2"]
shap_global("1-2", test_1_2)
lime_local("1-2", train_1_2, samples_df=test_1_2, indices=[0, 1])
```

## Strategy definitions

| Strategy | Training | Testing |
|---|---|---|
| 1 | Stratified random 80% rows | Remaining random 20% rows |
| 2 | FSR interval shared by classes 0 and 1 | Outside shared interval |
| 3 | Outside shared interval | Inside shared interval |

FSR interval = `[max(min(FSR class0), min(FSR class1)), min(max(FSR class0), max(FSR class1))]` (inclusive).

**Interpretation / cautions:** S1, S2 and S3 evaluate on **different test distributions**: do not rank their test accuracy as if the tests were identical. FSR boundaries are computed on the full study population as requested; this is a transductive split definition, not an unseen external validation procedure. If the same subject contributes multiple rows, the row-level random split can leak subject information (the code warns). Filtering can also create only one-class training sets or tiny class counts; such runs are skipped with a recorded reason. Data preprocessing intentionally no longer drops rows with missing feature values; XGBoost can handle missing feature values after StandardScaler, depending on version. CV scaling is inside the pipeline, preventing fold-level scaler leakage. Family 3 includes FSR and numerical NLP features generated from free_response_TDprof_norm; this can be useful for studying distribution shifts but may also make FSR-region prediction heavily dependent on FSR itself.

`trial_data_preprocess.py` is retained from your upload (its original `Data_v4` constant remains). The LLM characteristic-extractor agent integration is not activated; NLP text statistics are retained.

## Family 3: Free-response NLP features

The raw `free_response_TDprof_norm` string cannot be passed directly to XGBoost. Family 3 is configured as `FSR`, `TDNorm_avg_PE`, `TDnorm_subcat_learning` plus fifteen engineered numeric NLP features (length, sentiment, lexical diversity, readability). Preprocessing generates these once and caches them. Run `python -m Modeling.train --model 3-1 --preprocess` to regenerate master features, then `python -m Modeling.train --model 3-2` and `--model 3-3`. Existing cached master data lacking NLP features is automatically upgraded. The approach is *text statistics*, not full TF-IDF or contextual text embeddings; use a text vectorizer if you want to capture content such as specific liked activities.
