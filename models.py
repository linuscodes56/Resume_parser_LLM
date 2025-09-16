from sqlalchemy import Column, String, Integer, LargeBinary, Boolean, JSON, TIMESTAMP
from sqlalchemy.ext.declarative import declarative_base
import uuid
import datetime

Base = declarative_base()

def generate_uuid():
    return str(uuid.uuid4())

class Resume(Base):
    __tablename__ = "resumes"

    id = Column(String, primary_key=True, default=generate_uuid)
    file_name = Column(String, nullable=False)
    file_bytes = Column(LargeBinary, nullable=False)
    options = Column(JSON, nullable=False)  # store ProcessingOptions
    status = Column(String, default="processing")
    uploaded_at = Column(TIMESTAMP, default=datetime.datetime.utcnow)
