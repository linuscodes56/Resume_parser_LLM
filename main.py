from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
import fitz  # PyMuPDF
from docx import Document
import tempfile
import os
import json
import yaml
from typing import List
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from langchain.prompts.chat import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate
)

# Load config
with open("config.json", "r") as f:
    config = json.load(f) or {}

GOOGLE_API_KEY = config.get("GEMINI_API_KEY")
if not GOOGLE_API_KEY:
    raise RuntimeError("⚠️ Set GEMINI_API_KEY in config.yaml")

app = FastAPI(title="Resume Parser & JD Scorer Backend")

# Initialize Gemini embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=GOOGLE_API_KEY
)

# ----------------- TEXT EXTRACTION -----------------
def extract_text_from_pdf(file: UploadFile) -> str:
    text = ""
    file.file.seek(0)
    with fitz.open(stream=file.file.read(), filetype="pdf") as doc:
        for page in doc:
            text += page.get_text()
    return text.strip()

def extract_text_from_docx(file_path: str) -> str:
    doc = Document(file_path)
    return "\n".join([p.text for p in doc.paragraphs]).strip()

def extract_text_from_txt(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read().strip()

def extract_text(file: UploadFile) -> str:
    if file.filename.endswith(".pdf"):
        return extract_text_from_pdf(file)
    elif file.filename.endswith(".docx"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp:
            tmp.write(file.file.read())
            return extract_text_from_docx(tmp.name)
    elif file.filename.endswith(".txt"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as tmp:
            tmp.write(file.file.read())
            return extract_text_from_txt(tmp.name)
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported file format: {file.filename}")

# ----------------- RESUME PARSER -----------------
def extract_resume_entities(text: str):
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=GOOGLE_API_KEY)

    system_prompt = """
        You are a professional resume parser.
        Extract the following fields from resume text and return in strict JSON:

        {{
        "name": "",
        "linkedin": "",
        "github": "",
        "email": "",
        "phone_number": "",
        "skills_top_10": [],
        "college_name": "",
        "work_experience(in years)": "",
        "certifications": [],
        "projects": []
        }}

        Rules:
        - Always return valid JSON (no markdown, no extra text, no backticks).
        - If missing, set "" or [].
        - Extract up to 10 skills.
        - For college_name, return highest degree institution.
        - total work_experience in years (e.g. 3.5).
        - for certifications, return list of certifications only (no dates).
        - for projects, return list of project titles only (no descriptions or links).
        - Do not add any fields not mentioned above.
        """

    human_prompt = "Resume Text:\n{resume_text}"

    chain = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", human_prompt)
    ]) | llm

    response = chain.invoke({"resume_text": text})
    raw = response.content

    # Clean backticks or code blocks
    raw = raw.strip()
    if raw.startswith("```"):
        raw = "\n".join(raw.split("\n")[1:-1])  # remove first and last lines (```json ... ```)

    try:
        parsed_json = json.loads(raw)
        return parsed_json
    except json.JSONDecodeError:
        return {"error": "Failed to parse JSON", "raw_output": raw}

# ---------- JD Parsing ----------
def parse_jd_entities(text: str):
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=GOOGLE_API_KEY)
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         """
You are a job description parser.
Extract these fields in JSON:

{
"skills": [],
"experience_required": "",
"education_required": "",
"keywords": []
}
"""),
        ("human", "JD Text:\n{jd_text}")
    ])
    chain = prompt | llm
    response = chain.invoke({"jd_text": text})
    try:
        return json.loads(response.content)
    except:
        return {"error": "Failed to parse JSON", "raw_output": response.content}
    

# ----------------- COMMON FILE PARSER -----------------
async def parse_file_with_llm(file: UploadFile, parse_type: str = "resume"):
    text = extract_text(file)
    if not text.strip():
        raise HTTPException(status_code=400, detail="No text extracted from file")

    if parse_type == "resume":
        parsed = extract_resume_entities(text)
        return {"filename": file.filename, "parsed": parsed}
    else:  # parse_type == "jd"
        parsed = {"jd_text": text}

        return {"filename": file.filename, "parsed": parsed, "raw_text": text}

# ----------------- API ENDPOINTS -----------------
@app.post("/parse-resume/")
async def parse_jd(files: List[UploadFile] = File(...)):
    results = []
    for file in files:
        parsed = await parse_file_with_llm(file, parse_type="resume")
        results.append(parsed)
    return results


# ---------- Scoring ----------
def compute_resume_score(resume, jd, weights=None):
    weights = weights or {"skills":0.4,"experience":0.3,"education":0.2,"keywords":0.1}
    score = 0.0

    # Skill overlap
    resume_skills = set([s.lower() for s in resume.get("skills_top_10",[])])
    jd_skills = set([s.lower() for s in jd.get("skills",[])])
    skill_score = len(resume_skills & jd_skills)/max(len(jd_skills),1)
    
    # Experience relevance (simplified: match keywords in experience)
    exp_text = resume.get("work_experience","").lower()
    exp_score = 1.0 if any(word.lower() in exp_text for word in jd.get("experience_required","").split()) else 0.0

    # Education match
    edu_score = 1.0 if jd.get("education_required","").lower() in resume.get("college_name","").lower() else 0.0

    # Keyword density
    jd_keywords = jd.get("keywords",[])
    res_text = " ".join([
        resume.get("work_experience",""),
        " ".join(resume.get("skills_top_10",[])),
        resume.get("projects",""),
        " ".join(resume.get("certifications",[]))
    ]).lower()
    if jd_keywords:
        keyword_score = sum(res_text.count(k.lower()) for k in jd_keywords)/len(jd_keywords)
        keyword_score = min(keyword_score,1.0)
    else:
        keyword_score = 0.0

    # Weighted score
    score = skill_score*weights["skills"] + exp_score*weights["experience"] + edu_score*weights["education"] + keyword_score*weights["keywords"]
    return round(score,3)

# ---------- API ----------
@app.post("/rank-resumes/")
async def rank_resumes(jd_file: UploadFile = File(...), resumes: list[UploadFile] = File(...)):
    try:
        # Extract JD text
        jd_text = extract_text(jd_file)
        jd_entities = parse_jd_entities(jd_text)

        results = []
        for file in resumes:
            res_text = extract_text(file)
            res_entities = extract_resume_entities(res_text)
            score = compute_resume_score(res_entities, jd_entities)
            results.append({
                "filename": file.filename,
                "score": score,
                "parsed_resume": res_entities
            })

        # Sort by score descending
        results = sorted(results, key=lambda x: x["score"], reverse=True)
        return JSONResponse(content={"ranking": results})

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))