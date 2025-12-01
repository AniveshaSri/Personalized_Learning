from sqlalchemy import Column, Integer, String, Float
from database import Base

# === USERS TABLE ===
class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True)
    password = Column(String)
    role = Column(String, default="student")  # student or admin


# === QUIZ RESULTS TABLE ===
class QuizResult(Base):
    __tablename__ = "quiz_results"

    id = Column(Integer, primary_key=True, index=True)
    student_id = Column(Integer)
    topic = Column(String)
    score = Column(Integer)