# AIML Machine Failure Prediction Project

## Files
- `Machine_Failure_Naive_Bayes_Clean_Notebook.ipynb` — cleaned and compartmentalized Jupyter Notebook.
- `machine_failure_gui.py` — interactive Tkinter GUI.
- `final_naive_bayes_machine_failure_model.joblib` — generated after running the notebook.
- `ai4i2020(1).csv` — use the supplied dataset file.

## Run order
1. Put the CSV, notebook, GUI file and generated `.joblib` file in the same folder.
2. Open the notebook in Jupyter.
3. Run all cells from top to bottom.
4. The last model-saving cell creates `final_naive_bayes_machine_failure_model.joblib`.
5. Run:
   `python machine_failure_gui.py`

## Important
The notebook uses Naïve Bayes as the project model, as required by the project aim. The GUI loads that saved Naïve Bayes pipeline and accepts live inputs.
