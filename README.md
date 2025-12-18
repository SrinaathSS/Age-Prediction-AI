Age Prediction AI - Full Stack

A professional application for estimating age from facial images using a multi-model approach (Ensemble + Transfer Learning).

🚀 Key Features

Multi-Model Support: Compare Transfer Learning (ResNet50), a 3-model Ensemble, or a Hybrid approach.

Django Backend: Robust API handling image processing and model inference.

React Frontend: Modern, interactive UI with a step-by-step workflow.

AI Insights: Integrated with Gemini API for personalized health and skincare tips.

📁 Repository Structure

backend/: Django project files and API logic.

frontend/: React + Vite application source code.

training/: Python scripts for recreating the models in Google Colab.

⚠️ Important: Models Not Included

To keep this repository lightweight, the trained binary files (.keras and .onnx) are excluded.
To run the project locally:

Train the models using the script in the training/ folder.

Place the resulting files in the backend/Models/ directory.

🛠 Setup

Backend:

cd backend
pip install -r requirements.txt
python manage.py runserver


Frontend:

cd frontend
npm install
npm start
