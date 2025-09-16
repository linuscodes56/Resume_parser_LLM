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
        "storage": "in-memeory",    # simulated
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
            "status": "available" if file_exists else "missing"
        })

    return {"count": len(resumes), "resumes": resumes}


@app.post(
    "/resumes/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload and Parse Resume",
    tags=["Resume Processing"],
)
async def upload_resume(
    file: UploadFile = File(..., description="Resume file to upload"),
    extractTechnologies: Optional[bool] = Form(False),
    performOCR: Optional[bool] = Form(False),
    enhanceWithAI: Optional[bool] = Form(False),
    anonymize: Optional[bool] = Form(False),
    language: Optional[str] = Form("en"),
):
    """
    Upload a resume file for AI-powered parsing and data extraction.
    Supports PDF, DOCX, TXT, and image formats with OCR.
    """

    # --- File validation ---
    MAX_SIZE_MB = 10
    SUPPORTED_FORMATS = {"pdf", "docx", "doc", "txt", "jpg", "png"}

    filename = file.filename
    content_type = file.content_type or ""
    content = await file.read()
    file_size = len(content)
    await file.seek(0)

    # Check size
    if file_size > MAX_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=ErrorResponse(
                error="FILE_TOO_LARGE",
                message=f"File size exceeds maximum limit of {MAX_SIZE_MB}MB",
                details={"maxSize": f"{MAX_SIZE_MB}MB", "receivedSize": f"{round(file_size/1024/1024, 2)}MB"},
            ).dict(),
        )

    # Check format
    ext = filename.split(".")[-1].lower()
    if ext not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=ErrorResponse(
                error="UNSUPPORTED_FORMAT",
                message="File format not supported",
                details={"supportedFormats": list(SUPPORTED_FORMATS), "receivedFormat": ext},
            ).dict(),
        )

    # --- Store in memory ---
    job_id = str(uuid.uuid4())
    options = ProcessingOptions(
        extractTechnologies=extractTechnologies,
        performOCR=performOCR,
        enhanceWithAI=enhanceWithAI,
        anonymize=anonymize,
        language=language   ,
    )


    resume_store[job_id] = {
        "file_name": filename,
        "file_bytes": content,
        "options": options.dict(),
        "status": "processing",
    }

    # --- Response ---
    response = UploadResponse(
        id=job_id,
        status="processing",
        message="Resume uploaded successfully",
        estimatedProcessingTime=30,
        webhookUrl=None,
    )
    return JSONResponse(content=response.dict(), status_code=status.HTTP_202_ACCEPTED)


# ==== Extra endpoint to fetch job data (for later use) ====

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
        - Think before extracting the total work_experience in years (e.g. 3.5). 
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
    
# ----------------- API -----------------
# @app.get("/resumes/{job_id}", tags=["Resume"])
async def get_resume(job_id: str):
    """
    Fetch and re-parse resume for a given job_id.
    Ensures fresh parsing output.
    """
    if job_id not in resume_store:
        raise HTTPException(status_code=404, detail="Job ID not found")

    job = resume_store[job_id]

    for key, value in job.items():
        if key != "file_bytes":
            print(f"{key}: {value}")

    if "file_bytes" not in job:
        raise HTTPException(status_code=404, detail="Stored resume file not found")

    # Rebuild file from memory
    suffix = os.path.splitext(job["file_name"])[-1].lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(job["file_bytes"])
        file_path = tmp.name

    # Extract text
    if suffix == ".pdf":
        text = extract_text_from_pdf(file_path)
    elif suffix == ".docx":
        text = extract_text_from_docx(file_path)
    elif suffix == ".txt":
        text = extract_text_from_txt(file_path)
    else:
        raise HTTPException(status_code=400, detail="Unsupported file format")

    # Re-parse
    parsed_resume = extract_resume_entities(text)

    return {
        "id": job_id,
        "file_name": job["file_name"],
        "parsed_resume": parsed_resume,
        "status": "re-parsed"
    }