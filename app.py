from fastapi import FastAPI, File, UploadFile, Form, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, Dict
import uuid
import time
import datetime
import json
import os
from langchain_google_genai import ChatGoogleGenerativeAI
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
import aiofiles
import asyncio
from pathlib import Path

UPLOAD_DIR = Path("resumes")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ==== Load config ====
with open("config.json", "r") as f:
    config = json.load(f) or {}

GOOGLE_API_KEY = config.get("GEMINI_API_KEY")
if not GOOGLE_API_KEY:
    raise RuntimeError("⚠️ Set GEMINI_API_KEY in config.json")

app = FastAPI(
    title="Resume Processing API",
    description="Upload and parse resumes with AI-powered extraction",
    version="1.0.0",
)

# ==== Initialize LLM ====
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key=GOOGLE_API_KEY
)

startup_time = time.time()

# --------------------------------------------------------health-----------------------------------
# ==== Schema ====
class HealthResponse(BaseModel):
    status: str
    timestamp: str
    version: str
    uptime: int
    services: dict

# ==== Health Check Endpoint ====
@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    current_time = datetime.datetime.utcnow().isoformat() + "Z"
    uptime = int(time.time() - startup_time)

    services = {
        "database": "in-memory",   # simulated
        "Cloud_storage": "None",    # simulated
        "ai_service": "unknown"
    }

    # Try a minimal LLM ping
    try:
        response = llm.invoke("ping")
        if response and hasattr(response, "content"):
            services["ai_service"] = "operational"
            services["ai_response"] = response.content
            overall_status = "healthy"
        else:
            services["ai_service"] = "unexpected response"
            overall_status = "degraded"
    except Exception as e:
        services["ai_service"] = f"error: {str(e)}"
        overall_status = "degraded"

    return HealthResponse(
        status=overall_status,
        timestamp=current_time,
        version=app.version,
        uptime=uptime,
        services=services
    )


# ==== Schemas ====
class ProcessingOptions(BaseModel):
    extractTechnologies: Optional[bool] = False
    performOCR: Optional[bool] = False
    enhanceWithAI: Optional[bool] = False
    anonymize: Optional[bool] = False
    language: Optional[str] = "en"


class UploadResponse(BaseModel):
    id: str
    status: str
    message: str
    estimatedProcessingTime: int
    webhookUrl: Optional[str] = None


class ErrorResponse(BaseModel):
    error: str
    message: str
    details: Optional[dict] = None


# ==== In-Memory Store ====
# job_id -> {"file_name": str, "file_bytes": bytes, "options": ProcessingOptions, "status": str}
resume_store: Dict[str, dict] = {}


# ==== Endpoint ====
@app.get("/resumes", tags=["Resume"])
async def list_resumes():
    """
    List all uploaded resumes with their IDs, file names, and status.
    """
    if not resume_store:
        return {"message": "No resumes uploaded yet", "resumes": []}

    resumes = []
    for job_id, data in resume_store.items():
        file_exists = os.path.exists(data.get("file_path", ""))
        resumes.append({
            "id": job_id,
            "file_name": data.get("file_name"),
            "file_path": data.get("file_name"),
            "status": data.get("status", "unknown"),
        })

    return {"count": len(resumes), "resumes": resumes}

import os
from pathlib import Path

UPLOAD_DIR = Path("resumes")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

@app.post(
    "/resumes/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload and Parse Resume",
    tags=["Resume Processing"],
)
async def upload_resume(
    files: List[UploadFile] = File(..., description="One or more resume files to upload"),
    extractTechnologies: Optional[bool] = Form(False),
    performOCR: Optional[bool] = Form(False),
    enhanceWithAI: Optional[bool] = Form(False),
    anonymize: Optional[bool] = Form(False),
    language: Optional[str] = Form("en"),
    user_disk_storage: Optional[bool] = Form(False),   
):
    MAX_SIZE_MB = 10
    SUPPORTED_FORMATS = {"pdf", "docx", "doc", "txt", "jpg", "png"}

    job_ids = []

    for file in files:
        filename = file.filename
        ext = filename.split(".")[-1].lower()

        if ext not in SUPPORTED_FORMATS:
            raise HTTPException(status_code=415, detail=f"Unsupported format for {filename}")

        job_id = str(uuid.uuid4())

        if user_disk_storage:
            # ✅ Save file on disk
            file_path = UPLOAD_DIR / f"{job_id}_{filename}"
            content = await file.read()
            if len(content) > MAX_SIZE_MB * 1024 * 1024:
                raise HTTPException(status_code=413, detail=f"File {filename} too large")

            async with aiofiles.open(file_path, "wb") as f:
                await f.write(content)

            resume_store[job_id] = {
                "file_name": filename,
                "file_path": str(file_path),   # store path
                "options": ProcessingOptions(
                    extractTechnologies=extractTechnologies,
                    performOCR=performOCR,
                    enhanceWithAI=enhanceWithAI,
                    anonymize=anonymize,
                    language=language,
                ).dict(),
                "status": "processing",
            }

        else:
            # ✅ Keep file in memory
            content = await file.read()
            if len(content) > MAX_SIZE_MB * 1024 * 1024:
                raise HTTPException(status_code=413, detail=f"File {filename} too large")

            resume_store[job_id] = {
                "file_name": filename,
                "file_bytes": content,  # keep in memory
                "options": ProcessingOptions(
                    extractTechnologies=extractTechnologies,
                    performOCR=performOCR,
                    enhanceWithAI=enhanceWithAI,
                    anonymize=anonymize,
                    language=language,
                ).dict(),
                "status": "processing",
            }

        # 🔹 Fire async task
        asyncio.create_task(process_resume(job_id, user_disk_storage))
        job_ids.append(job_id)

    # ⏳ Estimate processing time → grows like 3, 9, 18, 30...
    estimated_time = (len(job_ids) * (len(job_ids) + 1) // 2) * 3

    if len(job_ids) == 1:
        response = UploadResponse(
            id=job_ids[0],
            status="processing",
            message="Resume uploaded successfully",
            estimatedProcessingTime=estimated_time,
            webhookUrl=None,
        ).dict()
    else:
        response = {
            "jobs": [
                UploadResponse(
                    id=j_id,
                    status="processing",
                    message="Resume uploaded successfully",
                    estimatedProcessingTime=estimated_time,
                    webhookUrl=None,
                ).dict()
                for j_id in job_ids
            ]
        }

    return JSONResponse(content=response, status_code=status.HTTP_202_ACCEPTED)


# ✅ Updated processor
async def process_resume(job_id: str, user_disk_storage: bool):
    try:
        job = resume_store[job_id]

        if user_disk_storage:
            file_path = job["file_path"]
            suffix = os.path.splitext(file_path)[-1].lower()
        else:
            # Write memory bytes to temp file just for processing
            suffix = os.path.splitext(job["file_name"])[-1].lower()
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(job["file_bytes"])
                file_path = tmp.name

        # Extract text depending on file type
        if suffix == ".pdf":
            text = extract_text_from_pdf(file_path)
        elif suffix == ".docx":
            text = extract_text_from_docx(file_path)
        elif suffix == ".txt":
            text = extract_text_from_txt(file_path)
        else:
            resume_store[job_id]["status"] = "failed"
            resume_store[job_id]["error"] = f"Unsupported file type {suffix}"
            return

        # Run entity extraction
        parsed_resume = extract_resume_entities(text)

        # Save results back
        resume_store[job_id]["parsed_resume"] = parsed_resume
        resume_store[job_id]["status"] = "completed"

    except Exception as e:
        resume_store[job_id]["status"] = "failed"
        resume_store[job_id]["error"] = str(e)

# ==== Extra endpoint to fetch job data (for later use) ====

@app.get("/resumes/{job_id}", tags=["Resume"])
async def get_resume(job_id: str):
    if job_id not in resume_store:
        raise HTTPException(status_code=404, detail="Job ID not found")

    job = resume_store[job_id]

    return {
        "id": job_id,
        "file_name": job["file_name"],
        "status": job["status"],
        "parsed_resume": job.get("parsed_resume"),
    }

@app.get("/resumes/{id}/status")
async def get_processing_status(id: str):
    if id not in resume_store:
        raise HTTPException(status_code=404, detail="Job ID not found")

    job = resume_store[id]

    return {
        "id": id,
        "status": job.get("status", "processing")
    }

# ----------------- TEXT EXTRACTION -----------------
def extract_text_from_pdf(file_path: str) -> str:
    text = ""
    links = []

    with fitz.open(file_path) as doc:
        for page in doc:
            # Extract page text
            text += page.get_text()
            
            # Extract hyperlinks from the page
            for link in page.get_links():
                if "uri" in link:
                    links.append(link["uri"])
    
    # Remove duplicates and append links at the end
    unique_links = list(set(links))
    if unique_links:
        text += "\n\nLinks found in PDF:\n" + "\n".join(unique_links)
    
    return text.strip()


def extract_text_from_docx(file_path: str) -> str:
    doc = Document(file_path)
    return "\n".join([p.text for p in doc.paragraphs]).strip()


def extract_text_from_txt(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read().strip()


def extract_text(file: UploadFile) -> str:
    suffix = os.path.splitext(file.filename)[-1].lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file.file.read())
        tmp_path = tmp.name

    if suffix == ".pdf":
        return extract_text_from_pdf(tmp_path)
    elif suffix == ".docx":
        return extract_text_from_docx(tmp_path)
    elif suffix == ".txt":
        return extract_text_from_txt(tmp_path)
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported file format: {file.filename}")


# ----------------- RESUME PARSER -----------------
def extract_resume_entities(text: str):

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
        - Think before extracting the total work_experience in years (e.g. 3.5, 6.5, 7.8). 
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
    raw = response.content.strip()

    # Clean accidental code fencing
    if raw.startswith("```"):
        raw = "\n".join(raw.split("\n")[1:-1])

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"error": "Failed to parse JSON", "raw_output": raw}
    

class JobMatchingRequest(BaseModel):
    resumeId: str
    jd_text: dict

@app.post(
    "/resumes/match",
    summary="Match Resume with Job Description",
    tags=["Resume Processing"],
)
async def match_resume_with_job(payload: JobMatchingRequest):
    id = payload.resumeId
    jd_text = payload.jd_text

    if id not in resume_store:
        raise HTTPException(status_code=404, detail="Resume not found")

    resume = resume_store[id]

    if "parsed_resume" not in resume:
        raise HTTPException(status_code=400, detail="Resume not yet processed")

    # Prepare LLM prompt
    prompt = f"""
    You are a resume-job matching engine.
    Compare the following Resume and Job Description.
    Think before assigning the scores and recommendations.

    ⚠️ Important instructions:
    1. RETURN ONLY valid JSON.  
    2. DO NOT include any text, explanation, commentary, or extra words.  
    3. Ensure JSON is properly formatted with no trailing commas.  
    4. Follow this schema exactly:


    Resume:
    {resume['parsed_resume']}
    
    Job Description:
    {jd_text}
    
    JSON Schema:
    {{
      "matchId": "match-<uuid>",
      "resumeId": "{id}",
      "jobTitle": "<string>",
      "company": "<string>",
      "matchingResults": {{
        "overallScore": <int 0-100>,
        "confidence": <float 0-1>,
        "recommendation": "Strong Match | Moderate Match | Weak Match",
        "categoryScores": {{
          "skillsMatch": {{"score": <int>, "weight": 35}},
          "experienceMatch": {{"score": <int>, "weight": 25}},
          "educationMatch": {{"score": <int>, "weight": 15}},
          "roleAlignment": {{"score": <int>, "weight": 15}},
          "locationMatch": {{"score": <int>, "weight": 10}}
        }},
        "strengthAreas": [ "string" ],
        "gapAnalysis": {{
          "criticalGaps": [
            {{
              "category": "technical_skills",
              "missing": "string",
              "impact": "low|medium|high",
              "suggestion": "string"
            }}
          ]
        }}
      }},
      "explanation": {{
        "summary": "string",
        "keyFactors": [ "string" ],
        "recommendations": [ "string" ]
      }},
    }}
    """

    # Call LLM
    response = llm.invoke(prompt)
    import re 
    cleaned_response = re.sub(r',(\s*[\}\]])', r'\1', response.content)  # remove trailing commas


    try:
        print("111",cleaned_response,"2222")
        result = json.loads(cleaned_response)
    except Exception:
        raise HTTPException(status_code=500, detail="LLM did not return valid JSON")

    # Inject system fields
    result["matchId"] = "match-" + str(uuid.uuid4())
    result["resumeId"] = id
    result["metadata"]["matchedAt"] = datetime.datetime.utcnow().isoformat() + "Z"

    return result
