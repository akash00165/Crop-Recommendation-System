<div align="center">

# 🌱 Crop Recommendation System

**Explore which crops match a field’s soil and climate, from a simple soil description to a full lab report.**

![Python](https://img.shields.io/badge/Python-3.11-306998?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/API-Flask-16372D?style=flat-square&logo=flask)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Crops](https://img.shields.io/badge/Crop_classes-12-228B56?style=flat-square)

[Try the demo](#try-the-demo) · [Model results](#model-results) · [Run the API](#run-the-api) · [Project files](#project-files)

</div>

What can you recommend when someone knows the soil type and growing season but has no lab report? This project explores that question through three ways to describe the same field. Start with broad estimates, use a soil kit, or enter all seven measurements directly.

The **browser demo** uses JavaScript rules and works on its own. The **Flask API** uses a trained Random Forest to rank crops. The two can give different answers because the browser’s API call is currently commented out.

## Try the demo

Open [app/index.html](app/index.html) in a browser. Pick a mode, enter the available information, and request a recommendation. No Python setup is needed for this demo.

| Mode | What you provide | How the API handles it |
| --- | --- | --- |
| 🌾 Simple | Soil type, temperature level, humidity level, rainfall level, and season | Estimates nutrients and pH from soil type and adjusts temperature for the season. |
| 🧪 Soil kit | Low, medium, or high N, P, and K readings, a pH category, and season | Uses the midpoint of each soil range and estimates climate from the season. |
| 📊 Expert | Seven numerical readings | Uses the measurements directly after checking their ranges. |

**Try an experiment.** Keep the soil readings fixed in Expert mode and change only rainfall. Compare the recommendations, then repeat the experiment through the API to see where the rules and model disagree.

## How it works

```mermaid
flowchart TD
    A["Choose an input mode"] --> B["Simple or soil kit"]
    A --> C["Expert readings"]
    B --> D["Estimate missing measurements"]
    D --> E["Seven numeric features"]
    C --> E
    E --> F["StandardScaler"]
    F --> G["Random Forest with 100 trees"]
    G --> H["Ranked crops and growing notes"]
```

The API uses nitrogen, phosphorus, and potassium in kg/ha, temperature in °C, relative humidity in %, soil pH, and rainfall in mm. After prediction, it looks up the recommended crop’s season, major growing states in India, and a growing tip.

## Model results

The [bundled CSV](data/crop_data.csv) contains **1,200 rows across 12 crop classes**, with 100 examples per class. A stratified 80/20 split gives 960 training rows and 240 test rows.

| Classifier | Correct predictions | Test accuracy |
| --- | ---: | ---: |
| **Random Forest** | **236 / 240** | **98.33%** |
| Gaussian Naive Bayes | 231 / 240 | 96.25% |
| Support Vector Machine · RBF | 231 / 240 | 96.25% |
| Decision Tree | 229 / 240 | 95.42% |

These results come from a reproduction of the training script’s split and classifier settings using scikit-learn 1.8.0 and random seed 42. The script also runs five-fold cross-validation and saves the Random Forest for the API.

| Classifier comparison | Feature importance |
| :---: | :---: |
| ![Accuracy comparison for the four classifiers](plots/model_comparison.png) | ![Relative importance of the seven inputs in the Random Forest](plots/feature_importance.png) |

<details>
<summary><strong>See all 12 crop labels</strong></summary>

Banana, chickpea, coconut, coffee, cotton, jute, lentil, maize, mango, pigeonpeas, rice, and wheat.

</details>

> [!IMPORTANT]
> The scores measure how well the classifiers recover labels in the bundled dataset. The dataset’s field provenance is unverified, and the script fits the scaler before splitting the data. For a stricter evaluation, fit preprocessing on each training fold and test on independent local field records. A model score does not estimate harvest success or yield.

## Run the API

Use Python 3.11 and run these commands from the project root, where `requirements.txt` sits alongside `app/`, `data/`, and `model/`.

### 1. Create a virtual environment

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS or Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies, train, and launch

```bash
python -m pip install -r requirements.txt
cd model
python train_model.py
cd ..
python app/app.py
```

Run training from inside `model/` so the relative data and plot paths resolve correctly. This regenerates the three model files and plots. The bundled encoder records scikit-learn 1.8.0, while the requirements pin 1.5.1. Retraining keeps the saved files consistent with your installed version.

Open [the health check](http://localhost:5000/) to confirm that the API is running. Use the Flask debug server for local development only.

### 3. Make a prediction

In a second terminal, run `python` and paste this example. The measurements come from the first row of the bundled CSV.

```python
import json
from urllib.request import Request, urlopen

field = {
    "N": 17.6, "P": 81.6, "K": 28.7,
    "temperature": 31.97, "humidity": 57.64,
    "ph": 7.46, "rainfall": 25.8
}

request = Request(
    "http://localhost:5000/predict/expert",
    data=json.dumps(field).encode(),
    headers={"Content-Type": "application/json"},
)
with urlopen(request) as response:
    result = json.load(response)

print(result["recommended_crop"], result["confidence"])
print(result["top_3_alternatives"])
```

The reproduced model ranked **pigeonpeas** first for this example. The API’s `top_3_alternatives` list includes the first-place crop. Scores may vary after retraining.

<details>
<summary><strong>API reference</strong></summary>

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/` | Check model status, features, and crop count |
| GET | `/crops` | List crops, seasons, and major growing states |
| POST | `/predict` | Choose a mode from the JSON payload |
| POST | `/predict/simple` | Submit soil and climate categories |
| POST | `/predict/kit` | Submit soil kit readings and season |
| POST | `/predict/expert` | Submit all seven measurements |

</details>

## Project files

| Path | Role |
| --- | --- |
| [app/index.html](app/index.html) | Standalone HTML, CSS, and JavaScript demo |
| [app/app.py](app/app.py) | Flask routes, input checks, and crop notes |
| [data/crop_data.csv](data/crop_data.csv) | Training examples and labels |
| [model/train_model.py](model/train_model.py) | Data exploration, model comparison, evaluation, and export |
| [model/generate_data.py](model/generate_data.py) | Optional synthetic data generator with a separate set of crop profiles and a machine-specific output path |
| [plots/](plots/) | Model comparison and feature importance charts |
| [requirements.txt](requirements.txt) | Python dependency versions |

## Next steps

- Connect the browser form to Flask and label each result with its source.
- Move scaling into a scikit-learn pipeline for cross-validation.
- Evaluate predictions on regional field data and report recall for each crop.

---
**Note: This project uses a dataset containing 1,200 samples across 12 crop classes, with additional crop recommendation datasets available on Kaggle for further training and expansion.**

**Built by Akash Angadi** 
