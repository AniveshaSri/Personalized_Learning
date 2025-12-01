from database import db

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(50))
    email = db.Column(db.String(50), unique=True)
    password = db.Column(db.String(100))
    learning_style = db.Column(db.String(50))
    target_gpa = db.Column(db.Float)
    career_goal = db.Column(db.String(100))
