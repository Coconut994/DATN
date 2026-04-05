def preprocess_data(data: dict):
    import joblib
    import json
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    import pandas as pd
    # load artifacts
    with open('models/feature_columns.json', 'r') as f:
        train_columns = json.load(f)
    scaler = joblib.load('models/scaler.pkl')
    stack = joblib.load('models/stacking_model.pkl')
    model_bert = SentenceTransformer('models/sentence_bert_model')
    raw_data = data
    raw_data.pop('Job Applicant Name')
    raw_data['Age_scaled'] = scaler.transform([[raw_data['Age']]])[0][0]
    resume_emb = model_bert.encode([raw_data['Resume']])
    jd_emb = model_bert.encode([raw_data['Job Description']])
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
    return y_pred[0]
# import pandas as pd
# sample_data = pd.read_csv('data//job_applicant_dataset.csv').iloc[:50]
# sample_data = sample_data.to_dict(orient = 'records')
# for data in sample_data:
#     result = preprocess_data(data)
#     print(f"Applicant: {data['Job Applicant Name']}, Predicted Match: {result}")
