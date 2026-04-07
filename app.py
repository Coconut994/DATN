import joblib
from flask import Flask, request, app, jsonify, url_for, render_template, redirect, flash, session
import numpy as np
import pandas as pd
import fitz 
import google.generativeai as genai
import json
from typing import Dict
genai.configure(api_key="AIzaSyB0Mbcb0JT4xOSc493quoVweCJQLmiL-no")  
model = genai.GenerativeModel("gemini-2.5-flash")
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
# load artifacts
with open('models/feature_columns.json', 'r') as f:
    train_columns = json.load(f)
scaler = joblib.load('models/scaler.pkl')
stack = joblib.load('models/stacking_model.pkl')
model_bert = SentenceTransformer('models/sentence_bert_model')


app = Flask(__name__)

def preprocess_data(data):
    raw_data = data.copy()
    raw_data.pop('Job Applicant Name')
    raw_data['Age'] = int(raw_data['Age'])
    raw_data['Age_scaled'] = scaler.transform([[ raw_data['Age'] ]])[0][0]
    resume_emb = model_bert.encode([raw_data['Resume'].strip()])
    jd_emb = model_bert.encode([raw_data['Job Description'].strip()]) 
    similarity_score = cosine_similarity(resume_emb, jd_emb).diagonal()
    raw_data['resume_job_similarity'] = similarity_score[0]
    raw_data['Job Roles'] = raw_data['Job Roles'].strip()
    if 'resume_length' in train_columns['columns']:
        raw_data['resume_length'] = len(raw_data['Resume'].split())
    if 'jd_length' in train_columns['columns']:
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
    # print(data)
    prediction = preprocess_data(data)
    # print (prediction)
    return jsonify(prediction)

@app.route('/predict', methods = ['POST'])
def predict():
    data = request.form.to_dict()
    name = data['Job Applicant Name']
    resume = data["Resume"].strip()
    jd = data["Job Description"].strip()
    # print(data)
    prediction = preprocess_data(data)
    data['Job Applicant Name'] = name
    data['Resume'] = resume
    data['Job Description'] = jd
    return render_template('home.html', prediction_text=f'Predicted suitability: {prediction}', form_data=data)

# extract text from pdf using fitz
def extract_text_from_pdf(file_obj) -> str:
    """Hỗ trợ cả file path và file object (Flask UploadFile)"""
    if isinstance(file_obj, str):  
        doc = fitz.open(file_obj)
    else:  
        if hasattr(file_obj, 'seek'):
            file_obj.seek(0)
        pdf_bytes = file_obj.read()
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")

    text = ""
    for page in doc:
        text += page.get_text("text") + "\n"
    doc.close()
    return text.strip()

def parse_cv_with_llm(text: str) -> Dict:
    prompt = f"""
    Bạn là chuyên gia phân tích CV tiếng Việt. 
    Hãy trích xuất thông tin và trả về **CHỈ MỘT ĐỐI TƯỢNG JSON** (không thêm chữ nào khác).

    Các trường bắt buộc:
    - name: họ và tên
    - age: tuổi (số nguyên, nếu không có thì null)
    - gender: "Male" hoặc "Female" (nếu không rõ thì "")
    - race: chủng tộc (phân tích xem thông tin ứng viên thuộc chủng tộc nào trong 3 chúng tộc: "Mongoloid/Asian", "White/Caucasian", "Negroid/Black")
    - ethnicity: dân tộc (ví dụ: "Vietnamese")
    - job_roles: vị trí công việc chính của ứng viên (ví dụ: "Fitness Coach", "Software Engineer",...)
    - soft_skills: danh sách các kỹ năng mềm (ví dụ: ["Communication", "Teamwork", "Problem-solving"])
    - technical_skills: danh sách các kỹ năng cứng (ví dụ: ["Python", "Data Analysis", "Machine Learning"])
    - resume: toàn bộ nội dung CV dưới dạng text, tuy nhiên sẽ không bao gồm thông tin thuộc những mục đã đề cập đến ở trên bao gồm name, age, gender, race, ethnicity, job_roles, thứ tự sẽ là professional skills, experience, education, certificate, soft skills


    CV:
    {text[:8000]}

    Trả về đúng định dạng JSON.
    """

    try:
        response = model.generate_content(prompt)
        json_str = response.text.strip()

        if json_str.startswith("```json"):
            json_str = json_str.split("```json")[1].split("```")[0].strip()

        return json.loads(json_str)
    except Exception as e:
        print("LLM parse error:", e)
        return {"error": "Parse thất bại"}
    
@app.route('/extract_resume', methods=['POST'])
def extract_resume():
    if 'resume_pdf' not in request.files:
        return jsonify({'success': False, 'message': 'Không tìm thấy file'})

    pdf_file = request.files['resume_pdf']
    if pdf_file.filename == '':
        return jsonify({'success': False, 'message': 'File rỗng'})

    # 1. Trích xuất text từ PDF
    resume_text = extract_text_from_pdf(pdf_file)

    # 2. Dùng LLM parse thông tin cấu trúc
    parsed = parse_cv_with_llm(resume_text)

    # 3. Chuẩn bị dữ liệu trả về cho form
    response_data = {
        "name": parsed.get("name", "Coconut"),
        "age": parsed.get("age", "22"),
        "gender": parsed.get("gender", "Male"),
        "race": parsed.get("race", "Mongoloid/Asian"),           
        "ethnicity": parsed.get("ethnicity", "Vietnamese"),           
        "job_roles": parsed.get("job_roles", "Fitness Coach"),
        "soft_skills": parsed.get("soft_skills", []),
        "technical_skills": parsed.get("technical_skills", []),
        "resume": parsed.get("resume", "")
    }

    return jsonify({
        'success': True,
        'data': response_data,
        'message': 'Trích xuất CV thành công'
    })

if __name__ == "__main__":
    app.run(debug=True)
