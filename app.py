from flask import Flask, request, render_template, redirect, url_for
import os
import spacy
from werkzeug.utils import secure_filename
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer, util
import numpy as np
from gensim.models import KeyedVectors

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

nlp = spacy.load("en_core_web_sm")

sbert_model = SentenceTransformer('all-MiniLM-L6-v2')

job_descriptions = {
    "Software Engineer": "Python, Java, JavaScript, Algorithms, Data Structures, SQL, Git, REST APIs",
    "Data Scientist": "Python, Machine Learning, Deep Learning, Statistics, SQL, Data Visualization, Pandas, NumPy",
    "Web Developer": "HTML, CSS, JavaScript, React, Node.js, Express, MongoDB, REST APIs"
}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/upload')
def upload():
    careers = ["Software Engineer", "Data Scientist", "Product Manager"]  # Example data
    return render_template('uploads.html', careers=careers)


# extract text from PDFs
def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = "".join([page.extract_text() or "" for page in reader.pages])
    return text

# Function to preprocess text
def preprocess_text(text):
    doc = nlp(text)
    return [token.text.lower() for token in doc if not token.is_stop and not token.is_punct]

def calculate_score_tfidf(resume_text, job_description):
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform([resume_text, job_description])
    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
    return similarity[0][0]

def calculate_score_sbert(resume_text, job_description):
    resume_embedding = sbert_model.encode(resume_text, convert_to_tensor=True)
    job_embedding = sbert_model.encode(job_description, convert_to_tensor=True)
    similarity = util.pytorch_cos_sim(resume_embedding, job_embedding)
    return similarity.item()

@app.route('/screen', methods=['POST'])
def screen_resumes():
    if 'resumes' not in request.files or 'career' not in request.form:
        return "Please upload resumes and select a career.", 400

    selected_career = request.form['career']
    job_description = job_descriptions.get(selected_career, "")

    required_skills = set(preprocess_text(job_description))

    resumes = request.files.getlist('resumes')
    results = []

    for resume in resumes:
        if resume.filename.endswith('.pdf'):
            resume_path = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(resume.filename))
            resume.save(resume_path)
            resume_text = extract_text_from_pdf(resume_path)

            resume_skills = set(preprocess_text(resume_text))

            raw_score = calculate_score_sbert(resume_text, job_description)
            scaled_score = round(raw_score * 10, 2) 

            missing_skills = required_skills - resume_skills

            results.append({
                'filename': resume.filename,
                'score': scaled_score,  
                'missing_skills': list(missing_skills)  
            })

    return render_template('results.html', results=results, career=selected_career)

if __name__ == '__main__':
    app.run(debug=True)