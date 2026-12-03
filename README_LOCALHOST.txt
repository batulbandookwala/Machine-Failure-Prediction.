# Machine Failure Prediction Using Naive Bayes — Machine Failure Machine Failure Prediction Using Naive Bayes

## Start
Open Anaconda Prompt / terminal in this folder, activate your existing Python environment, then run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Streamlit will print a Local URL, usually http://localhost:8501. Open it in your browser.

## Features
- Multi-tab dashboard: Command Center, Dataset Explorer, Model Lab, Live Prediction, Batch Scoring.
- Load the bundled AI4I dataset or upload another CSV.
- Train on a different CSV when it contains a binary target column (two distinct classes).
- Compare Gaussian Naive Bayes (required algorithm), balanced Random Forest and balanced Extra Trees.
- Choose test split, decision threshold and model-selection metric.
- View held-out test accuracy, precision, recall, F1, balanced accuracy, average precision, confusion matrix and classification report.
- Feature importance for tree-based champion models.
- Live prediction form using the selected model.
- Batch score CSVs with the same feature columns and download predictions.
- Save the selected model bundle for later sessions.

## Notes / limitations
- Arbitrary CSV support is not magic: a supervised model needs a target/label column with two classes for training.
- A CSV used only for batch scoring must contain the exact feature columns used during training.
- Class 1 is treated as the positive class after label encoding. Confirm that the second sorted target label is the failure class when uploading custom data.
- Model scores are estimates and are not a substitute for industrial safety procedures.
- The application processes uploaded files locally in the running Python process; it does not send them to a hosted service.
- The app's model-comparison workflow is an extension for practical analysis. Keep Gaussian Naive Bayes in the notebook/report to satisfy the specified project algorithm.
