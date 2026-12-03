import tkinter as tk
from tkinter import ttk, messagebox
import joblib
import pandas as pd
from pathlib import Path

MODEL_PATH = Path(__file__).with_name("final_naive_bayes_machine_failure_model.joblib")

artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
threshold = artifact["threshold"]


def predict():
    try:
        machine_type = type_var.get()
        air_temp = float(air_temp_var.get())
        process_temp = float(process_temp_var.get())
        rpm = float(rpm_var.get())
        torque = float(torque_var.get())
        wear = float(wear_var.get())

        data = pd.DataFrame([{
            "Type": machine_type,
            "Air temperature [K]": air_temp,
            "Process temperature [K]": process_temp,
            "Rotational speed [rpm]": rpm,
            "Torque [Nm]": torque,
            "Tool wear [min]": wear
        }])

        probability = float(model.predict_proba(data)[0, 1])
        prediction = int(probability >= threshold)

        if prediction == 1:
            result_var.set("FAILURE RISK DETECTED")
        else:
            result_var.set("NO FAILURE FLAGGED")

        probability_var.set(f"Failure probability: {probability:.2%}")
        threshold_var.set(f"Decision threshold: {threshold:.3f}")

    except ValueError:
        messagebox.showerror(
            "Invalid input",
            "Please enter valid numerical values for all measurement fields."
        )
    except Exception as exc:
        messagebox.showerror("Prediction error", str(exc))


root = tk.Tk()
root.title("Machine Failure Prediction — Naïve Bayes")
root.geometry("520x620")
root.resizable(False, False)

main = ttk.Frame(root, padding=25)
main.pack(fill="both", expand=True)

ttk.Label(
    main,
    text="Machine Failure Prediction",
    font=("Segoe UI", 20, "bold")
).pack(pady=(0, 5))

ttk.Label(
    main,
    text="Gaussian Naïve Bayes Predictive Maintenance Application",
    font=("Segoe UI", 10)
).pack(pady=(0, 20))

form = ttk.Frame(main)
form.pack(fill="x")

type_var = tk.StringVar(value="L")
air_temp_var = tk.StringVar(value="300.5")
process_temp_var = tk.StringVar(value="310.5")
rpm_var = tk.StringVar(value="1500")
torque_var = tk.StringVar(value="45")
wear_var = tk.StringVar(value="180")

fields = [
    ("Machine Type", type_var, ["L", "M", "H"]),
    ("Air Temperature [K]", air_temp_var, None),
    ("Process Temperature [K]", process_temp_var, None),
    ("Rotational Speed [rpm]", rpm_var, None),
    ("Torque [Nm]", torque_var, None),
    ("Tool Wear [min]", wear_var, None),
]

for row, (label, variable, values) in enumerate(fields):
    ttk.Label(form, text=label).grid(row=row, column=0, sticky="w", pady=8)

    if values:
        widget = ttk.Combobox(
            form,
            textvariable=variable,
            values=values,
            state="readonly",
            width=25
        )
    else:
        widget = ttk.Entry(form, textvariable=variable, width=28)

    widget.grid(row=row, column=1, sticky="ew", padx=(20, 0), pady=8)

form.columnconfigure(1, weight=1)

ttk.Button(
    main,
    text="Predict Machine Failure",
    command=predict
).pack(pady=25, ipadx=10, ipady=5)

result_var = tk.StringVar(value="Enter machine conditions and click Predict")
probability_var = tk.StringVar(value="")
threshold_var = tk.StringVar(value="")

result_label = ttk.Label(
    main,
    textvariable=result_var,
    font=("Segoe UI", 16, "bold"),
    anchor="center"
)
result_label.pack(fill="x", pady=10)

ttk.Label(
    main,
    textvariable=probability_var,
    font=("Segoe UI", 11)
).pack(pady=5)

ttk.Label(
    main,
    textvariable=threshold_var,
    font=("Segoe UI", 9)
).pack(pady=2)

ttk.Label(
    main,
    text="The application accepts live user inputs and sends them to the trained ML pipeline.",
    wraplength=450,
    justify="center"
).pack(pady=25)

root.mainloop()
