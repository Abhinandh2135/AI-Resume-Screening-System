from flask import Flask, render_template, request
import PyPDF2
from skills import SKILLS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# -------- Helper Functions --------

def extract_text_from_pdf(file):
    reader = PyPDF2.PdfReader(file)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text.lower()

def extract_skills(text):
    found_skills = []
    for skill in SKILLS:
        if skill in text:
            found_skills.append(skill)
    return found_skills

def calculate_similarity(resume_text, job_desc):
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform([resume_text, job_desc])
    similarity = cosine_similarity(vectors[0], vectors[1])
    return round(similarity[0][0] * 100, 2)

# -------- Routes --------

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/result", methods=["POST"])
def result():
    resume_file = request.files["resume"]
    job_desc = request.form["job_desc"].lower()

    resume_text = extract_text_from_pdf(resume_file)

    resume_skills = extract_skills(resume_text)
    job_skills = extract_skills(job_desc)

    match = calculate_similarity(resume_text, job_desc)
    missing_skills = list(set(job_skills) - set(resume_skills))

    return render_template(
        "result.html",
        match=match,
        resume_skills=resume_skills,
        missing_skills=missing_skills
    )

# -------- Main --------
if __name__ == "__main__":
    app.run(debug=True)
