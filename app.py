import joblib
from flask import Flask, request, app, jsonify, url_for, render_template, redirect, flash, session
import numpy as np
import pandas as pd
import pdfplumber
from google import genai
from google.genai import types
import json
from typing import Dict
from docx import Document
import os
from dotenv import load_dotenv
import re
load_dotenv()
Gemini_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = "gemini-2.5-pro"
client = genai.Client(
    api_key=Gemini_API_KEY
)
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
# load artifacts
with open('models/feature_columns.json', 'r') as f:
    train_columns = json.load(f)
scaler = joblib.load('models/scaler.pkl')
stack = joblib.load('models/stacking_model.pkl')
model_bert = SentenceTransformer('models/sentence_bert_model')
# Load model
stack = joblib.load('models/stacking_model.pkl')
import json
fill_data_path = "models/fill_data.json"
with open(fill_data_path, "r") as f:
    fill_data = json.load(f)


app = Flask(__name__)

def find_phone(text):
    if not text:
        return None
    text = text.split()
    for word in text:
        clean = re.sub(r'[^\d+]', '', word)
        if len(clean) >= 10:
            return clean
    return ""

def find_email(text):
    words = text.split()
    for word in words:
        cleaned = word.strip('.,;:!?()[]{}"\'')
        if re.match(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$', cleaned):
            return cleaned
    return ""

def analyze_cv_jd_with_llm(resume: str, job_description: str) -> Dict:

    prompt = f"""
    Bạn là chuyên gia phân tích CV và tuyển dụng tiếng Anh. Hãy phân tích CV ứng viên so với mô tả công việc (JD) bên dưới rồi trả về kết quả bằng tiếng Anh, người được đánh giá là người tải lên resume hay "you" trong tiếng Anh.
    Trả về **CHỈ MỘT ĐỐI TƯỢNG JSON DUY NHẤT**, không có bất kỳ chữ nào khác ngoài JSON.
    
    Cấu trúc JSON bắt buộc như sau:
    
    {{
        "summary": "Đoạn văn ngắn (3-5 câu) đánh giá tổng quát mức độ tương thích giữa CV và JD. Nêu điểm mạnh nổi bật và điểm cần cải thiện.",
        
        "skills": {{
            "technical_skills": {{
            "Tên kỹ năng kỹ thuật 1": 1,
            "Tên kỹ năng kỹ thuật 2": 0,
            ...
            }},
            "soft_skills": {{
            "Tên kỹ năng mềm 1": 1,
            "Tên kỹ năng mềm 2": 0,
            ...
            }}
        }},
        
        "sections": {{
            "Full Name": "Giá trị tên đầy đủ của ứng viên, hoặc rỗng nếu không có",
            "Phone": "Số điện thoại, hoặc rỗng nếu không có",
            "Email": "Địa chỉ email, hoặc rỗng nếu không có",
            "Summary": "Nội dung phần tóm tắt/mục tiêu nghề nghiệp trong CV, hoặc rỗng nếu không có",
            "Experience": "Mô tả ngắn gọn các kinh nghiệm làm việc, hoặc rỗng nếu không có",
            "Education": "Mô tả ngắn gọn học vấn, hoặc rỗng nếu không có",
            "Technical Skills": "Liệt kê các kỹ năng chuyên môn, hoặc rỗng nếu không có",
            "Soft Skills": "Liệt kê các kỹ năng mềm như ["problem-solving skills", "communication skills", ...], hoặc rỗng nếu không có"
        }}
    }}
    
    Hướng dẫn cho trường "skills":
    - Liệt kê TẤT CẢ kỹ năng mà JD yêu cầu (cả technical và soft skills).
    - Giá trị 1 = CV ứng viên có đề cập/thể hiện kỹ năng này.
    - Giá trị 0 = CV ứng viên KHÔNG có hoặc không đề cập kỹ năng này.
    - Nếu CV có kỹ năng nổi bật không có trong JD nhưng liên quan, cũng thêm vào với giá trị 1.
    
    CV ứng viên:
    {resume[:5000]}
    
    Mô tả công việc (JD):
    {job_description[:3000]}
    
    Trả về JSON hợp lệ, không có markdown, không có giải thích thêm.
    """
    
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            ),
            contents=prompt
        )
        json_str = response.text.strip()

        # Loại bỏ markdown code block nếu có
        if json_str.startswith("```json"):
            json_str = json_str.split("```json")[1].split("```")[0].strip()
        elif json_str.startswith("```"):
            json_str = json_str.split("```")[1].split("```")[0].strip()

        return json.loads(json_str)
    except Exception as e:
        print("LLM analyze error:", e)
        phone  = find_phone(resume)
        email = find_email(resume)
        return {
            "summary": "There is something wrong when we analyze the CV and JD, sorry for this inconvenience, hope you understand and come back later. But well, atleast the prediction percentage is still work :3.",
            "skills": {
                "technical_skills": {},
                "soft_skills": {}
            },
            "sections": {
                "Full Name": "", "Phone": phone, "Email": email,
                "Summary": "", "Experience": "", "Education": "",
                "Technical Skills": "", "Soft Skills": ""
            }
        }

def find_job_role(text):
    text = text.split()
    text = " ".join(text)
    job_role = ""
    for job in fill_data["List_Job"]:
        if job.lower() in text.lower():
            job_role = job
            break
    if job_role != "":
        return job_role
    else :
        key_words = {}
        for word in text.split():
            if word.lower() not in key_words:
                key_words[word.lower()] = 1;
            else:
                key_words[word.lower()] += 1
        final_value = 0
        for job in fill_data["List_Job"]:
            if job.lower().split()[0] not in key_words: 
                continue
            current_value = 0;
            for word in job.lower().split():
                if word in key_words:
                    current_value += key_words[word]
            if current_value > final_value:
                job_role = job
    if job_role == "":
        return fill_data["Job"]
    else:
        return job_role

def find_age(text):
    if not text:
        return None
    text_lower = text.lower()
    pattern1 = r'(?:age|age:)\s*[:\-]?\s*(\d{1,3})'
    pattern2 = r'age\s+of\s+(\d{1,3})'
    pattern3 = r'(\d{1,3})\s*(?:years?|yrs?|y/o|yo|year old|years old|year-old|years-old)'
    for parttern in [pattern1, pattern2, pattern3]:
        match = re.search(parttern, text_lower)
        if match:
            age = int(match.group(1))
            if 18 <= age <= 70:
                return age
    return fill_data["Age"]

def find_gender(text):
    if not text:
        return None
    text_lower = text.lower()
    if "female" in text_lower:
        return "Female"
    elif "male" in text_lower:
        return "Male"
    else:
        return fill_data["Gender"]

def preprocess_data(data):
    raw_data = data.copy()
    raw_data.pop('Job Applicant Name')
    raw_data['Age'] = int(raw_data['Age'])
    raw_data['Age_scaled'] = scaler.transform([[ raw_data['Age'] ]])[0][0]

    resume_text = raw_data['Resume'].strip()
    jd_text = raw_data['Job Description'].strip()
    
    raw_resume_text = raw_data.get('Raw_Resume', '').strip() or resume_text

    resume_emb = model_bert.encode([resume_text])
    jd_emb = model_bert.encode([jd_text]) 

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
    # y_pred = stack.predict(new_data)
    y_pred_proba = stack.predict_proba(new_data)[:, 1]
    score = int(y_pred_proba[0] * 100)
    print("Raw resume text:", raw_resume_text)
    analysis = analyze_cv_jd_with_llm(raw_resume_text, jd_text)
    print("LLM analysis result:", analysis)
    return {
        "score": score,
        "analysis": analysis
    }

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/input_page')
def input_page():
    return render_template('input_page.html', form_data={})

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
    result = preprocess_data(data)
    data['Job Applicant Name'] = name
    data['Resume'] = resume
    data['Job Description'] = jd
    
    score = result['score']
    analysis = result['analysis']

    return render_template(
        'result.html', 
        score=score,
        summary=analysis.get('summary', ''),
        technical_skills=analysis.get('skills', {}).get('technical_skills', {}),
        soft_skills=analysis.get('skills', {}).get('soft_skills', {}),
        sections=analysis.get('sections', {})
    )

def extract_text_from_pdf(file_obj) -> str:
    if hasattr(file_obj, 'seek'):
        file_obj.seek(0)

    text = ""
    with pdfplumber.open(file_obj) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text( layout=True)
            text += page_text

    return text.strip()
def extract_text_from_docx(file_obj) -> str:
    if hasattr( file_obj, 'seek'):
        file_obj.seek(0)
    doc = Document(file_obj)
    return "\n".join([para.text for para in doc.paragraphs]).strip()

def parse_cv_with_llm(text: str) -> Dict:
    prompt = f"""
    Bạn là chuyên gia phân tích CV tiếng Anh. 
    Hãy trích xuất thông tin và trả về **CHỈ MỘT ĐỐI TƯỢNG JSON** (không thêm chữ nào khác).

    Các trường bắt buộc:
    - name: họ và tên
    - age: tuổi (số nguyên, nếu không có thì null)
    - gender: "Male" hoặc "Female" (nếu không rõ thì "")
    - race: chủng tộc (phân tích xem thông tin ứng viên thuộc chủng tộc nào trong 3 chúng tộc: "Mongoloid/Asian", "White/Caucasian", "Negroid/Black")
    - ethnicity: dân tộc (phân tích xem thông tin ứng viên thuộc dân tộc nào trong các dân tộc: Vietnamese, Filipino, Chinese, Irish, Kenyan, African, Ghanaian, English, Japanese, Polish, Caribbean, French, Dutch, German, Jamaican, Korean, Indian, Nigerian, Ethiopian, Italian, Thai)
    - job_roles: vị trí công việc chính của ứng viên (ví dụ: "Fitness Coach", "Software Engineer",...)
    - soft_skills: danh sách các kỹ năng mềm (ví dụ: "Communication", "Teamwork", "Problem-solving", "delivering results", "adapting to dynamic environments", ...)
    - technical_skills: danh sách các kỹ năng cứng (ví dụ: ["Python", "Data Analysis", "Machine Learning", "Data Structures and Algorithms", ...])
    - resume: toàn bộ nội dung CV dưới dạng text, tuy nhiên sẽ không bao gồm thông tin thuộc những mục đã đề cập đến ở trên bao gồm name, age, gender, race, ethnicity, job_roles, thứ tự sẽ là Summary, Technical skills: cấu trúc sẽ là Proficient in [các kỹ năng], Experience, Education: cấu trúc sẽ là Holds [các bằng thể hiện trình độ học vấn], Certificate: cấu trúc sẽ là: Holds [các chứng chỉ đã có], Soft skills, những mục nào không có nội dung thì sẽ không cần thêm vô


    CV:
    {text[:8000]}

    Trả về đúng định dạng JSON.
    """

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            ),
            contents=prompt
        )
        json_str = response.text.strip()

        if json_str.startswith("```json"):
            json_str = json_str.split("```json")[1].split("```")[0].strip()

        return json.loads(json_str)
    except Exception as e:
        print("LLM parse error:", e)
        manual_data = {
            "name": "We don't found your name in the CV, sorry :(",
            "age": find_age(text),
            "gender": find_gender(text),
            "race": "",
            "ethnicity": "",
            "job_roles": find_job_role(text),
            "soft_skills": [],
            "technical_skills": [],
            "resume": text
        }
        return manual_data
    
@app.route('/extract_resume', methods=['POST'])
def extract_resume():
    if 'resume_pdf' not in request.files:
        return jsonify({'success': False, 'message': 'Không tìm thấy file'})

    pdf_file = request.files['resume_pdf']
    if pdf_file.filename == '':
        return jsonify({'success': False, 'message': 'File rỗng'})

    resume_text = extract_text_from_pdf(pdf_file)
    clone_resume_text = resume_text
    print("Extracted resume text:", resume_text[:500]) 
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
        "resume": parsed.get("resume", resume_text),
        "raw_resume": clone_resume_text
    }

    # print("Extracted CV data:", response_data)

    return jsonify({
        'success': True,
        'data': response_data,
        'message': 'Trích xuất CV thành công'
    })

@app.route('/extract_jd', methods=['POST'])
def extract_jd():
    if 'jd_file' not in request.files:
        return jsonify({'success': False, 'message': 'File not found'})

    file = request.files['jd_file']
    if file.filename == '':
        return jsonify({'success': False, 'message': 'File is empty'})

    filename = file.filename.lower()

    try:
        if filename.endswith('.pdf'):
            text = extract_text_from_pdf(file)
        elif filename.endswith('.docx'):
            text = extract_text_from_docx(file)
        else:
            return jsonify({'success': False, 'message': 'Unsupported file type( Only PDF and DOCX are supported)'})
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error processing file: {str(e)}'})
    return jsonify({
        'success': True,
        'jd_text': text,
        'message': 'Job description extracted successfully'
    })

if __name__ == "__main__":
    app.run(debug=True)
