import joblib
from flask import Flask, request, app, jsonify, url_for, render_template, redirect, flash, session
import numpy as np
import pandas as pd


app = Flask(__name__)

import json
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
# load artifacts
with open('models/feature_columns.json', 'r') as f:
    train_columns = json.load(f)
scaler = joblib.load('models/scaler.pkl')
stack = joblib.load('models/stacking_model.pkl')
model_bert = SentenceTransformer('models/sentence_bert_model')

def preprocess_data(data):
    raw_data = data
    raw_data.pop('Job Applicant Name')
    raw_data['Age'] = int(raw_data['Age'])
    raw_data['Age_scaled'] = scaler.transform([[ raw_data['Age'] ]])[0][0]
    resume_emb = model_bert.encode([raw_data['Resume'].strip()])
    jd_emb = model_bert.encode([raw_data['Job Description'].strip()]) 
    similarity_score = cosine_similarity(resume_emb, jd_emb).diagonal()
    raw_data['resume_job_similarity'] = similarity_score[0]
    raw_data['resume_length'] = len(raw_data['Resume'].split())
    raw_data['jd_length'] = len(raw_data['Job Description'].split())
    new_data = {}
    for col in train_columns['columns']:
        new_data[col] = 0
    for key, value in raw_data.items():
        if key in new_data:
            new_data[key] = value
        elif f'{key}_{value}' in new_data:
            new_data[f'{key}_{value}'] = 1
    new_data = pd.DataFrame([new_data])
    y_pred = stack.predict(new_data)
    # y_pred_proba = stack.predict_proba(new_data)[:, 1]
    return int(y_pred[0])
# Load model
stack = joblib.load('models/stacking_model.pkl')

@app.route('/')
def home():
    return render_template('home.html', prediction_text = None, form_data = {})

@app.route('/predict_api', methods = ['POST'])
def predict_api():
    data = request.json['data']
    print(data)
    prediction = preprocess_data(data)
    print (prediction)
    return jsonify(prediction)

@app.route('/predict', methods = ['POST'])
def predict():
    data = request.form.to_dict()
    name = data['Job Applicant Name']
    print(data)
    prediction = preprocess_data(data)
    data['Job Applicant Name'] = name
    return render_template('home.html', prediction_text=f'Predicted suitability: {prediction}', form_data=data)

if __name__ == "__main__":
    app.run(debug=True)
