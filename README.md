# 🐄 AgriGuard AI - Multimodal Livestock Health Surveillance System

## Overview

AgriGuard AI is an AI-powered livestock health surveillance platform designed to assist farmers and livestock owners in the early detection of animal diseases. The system uses deep learning and computer vision to analyze images of cattle, poultry, and goats, providing disease predictions, confidence scores, risk assessments, and AI-generated health guidance.

## Features

* 🐄 Cattle Disease Detection
* 🐔 Poultry Disease Detection
* 🐐 Goat Disease Detection
* 🤖 AI Health Guidance Assistant
* 📷 Camera-Based Diagnosis
* 📊 Health Routine Monitoring
* 📈 Prediction History Tracking
* 📚 Disease Knowledge Base
* ⚠️ Risk Assessment and Confidence Scoring

## Supported Diseases

### Cattle

* Healthy
* Foot and Mouth Disease (FMD)
* Infectious Bovine Keratoconjunctivitis (IBK)
* Lumpy Skin Disease (LSD)

### Poultry

* Healthy
* Coccidiosis
* Newcastle Disease
* Salmonella

### Goats

* Healthy
* Abscess / Swelling
* Mastitis
* Pink Eye
* Sore Mouth (ORF)

## Tech Stack

### Frontend

* Streamlit
* HTML
* CSS

### Backend

* Python

### Machine Learning

* PyTorch
* TorchVision
* MobileNetV2
* Scikit-learn

### Data Processing

* NumPy
* Pandas
* OpenCV
* Pillow (PIL)

### AI Integration

* OpenRouter API
* OpenAI-Compatible Models

## Project Workflow

1. User selects animal type.
2. User uploads or captures an image.
3. Image preprocessing is performed.
4. Corresponding AI model is loaded.
5. Disease prediction is generated.
6. Confidence score and risk level are displayed.
7. AI assistant provides health guidance.
8. Prediction is stored in history logs.

## Model Performance

| Model                 | Accuracy |
| --------------------- | -------- |
| Cattle Disease Model  | 87%      |
| Poultry Disease Model | 92%      |
| Goat Disease Model    | 65%      |

## Installation

```bash
git clone https://github.com/yourusername/AgriGuard-AI.git
cd AgriGuard-AI
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

```text
AgriGuard_AI/
│
├── app.py
├── models/
├── datasets/
├── assets/
├── utils/
├── requirements.txt
└── README.md
```

## Future Improvements

* Improve goat model accuracy with larger datasets.
* Real-time video disease detection.
* Mobile application deployment.
* Cloud-based monitoring system.
* IoT sensor integration.
* Explainable AI visualizations.

## Disclaimer

AgriGuard AI is intended for educational and early-warning support purposes only. It is not a substitute for professional veterinary diagnosis, laboratory testing, or treatment. Users should consult qualified veterinary professionals for medical decisions.

## Project Developer

* Ahmad Hassan Tanseel
