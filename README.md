# ❤️ Heart Disease Prediction Using Artificial Neural Network (ANN)

## 📌 Project Overview

Heart disease is one of the leading causes of mortality worldwide. Early prediction of cardiovascular risk can help in timely medical intervention and better decision-making.

This project develops an **Artificial Neural Network (ANN) based classification system** that predicts whether a person is likely to have heart disease based on clinical and health-related parameters.

The trained deep learning model is deployed as an interactive **Streamlit web application**, allowing users to enter patient details and receive instant prediction results with probability scores.

---

# 🎯 Project Objective

The main objectives of this project are:

- To build a deep learning model for heart disease prediction.
- To analyze important clinical parameters affecting heart health.
- To classify patients into:
  - ❤️ Heart Disease Detected
  - ✅ No Heart Disease Detected
- To deploy the trained ANN model as a user-friendly web application.

---

# 📂 Dataset Information

### Dataset Name:

**Heart Statlog Cleveland Hungary Final Dataset**

### Source:

Kaggle Dataset

### Dataset Type:

Binary Classification

### Number of Features:

11 Input Features

### Target:

`target`

- `0` → No Heart Disease
- `1` → Heart Disease

---

# 📊 Dataset Features Explanation

| Feature | Description |
|---------|-------------|
| Age | Age of the patient |
| Sex | Gender (0 = Female, 1 = Male) |
| Chest Pain Type | Type of chest pain experienced |
| Resting Blood Pressure | Blood pressure at rest |
| Cholesterol | Serum cholesterol level |
| Fasting Blood Sugar | 0 = ≤120 mg/dl, 1 = >120 mg/dl |
| Resting ECG | Electrocardiogram results |
| Maximum Heart Rate | Maximum heart rate achieved |
| Exercise Angina | 0 = No, 1 = Yes |
| Oldpeak | ST depression induced by exercise |
| ST Slope | Slope of peak exercise ST segment |

---

# 🔄 Machine Learning Workflow

The complete workflow followed in this project:

Input Layer
|
|---- 11 Features
|
Dense Layer
|
|---- 32 Neurons
|---- ReLU Activation
|
Dense Layer
|
|---- 16 Neurons
|---- ReLU Activation
|
Output Layer
|
|---- 1 Neuron
|---- Sigmoid Activation
|
Prediction
(0 or 1)


---

# ⚙️ Model Compilation

Optimizer:
Adam


Loss Function:
Binary Crossentropy


Activation Functions:   


Hidden Layers → ReLU

Output Layer → Sigmoid


---

# 📈 Model Performance

The ANN model achieved:
Test Accuracy: 85%


Evaluation metrics:

- Accuracy
- Loss
- Prediction Probability

---

# 🖥️ Streamlit Web Application Demo

The trained ANN model is deployed using Streamlit.

## Features of the Web Application:

✅ User-friendly interface  
✅ Patient information input  
✅ Binary values converted into meaningful labels  
✅ Real-time prediction  
✅ Prediction confidence percentage  
✅ Model accuracy display  



---

# Demo 





Author

Subhashini R

Artificial Intelligence and Data Science Student

