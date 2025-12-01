from flask import Blueprint, request, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
from models.user import User
from database import db

auth_bp = Blueprint('auth', __name__)

@auth_bp.route('/signup', methods=['POST'])
def signup():
    data = request.json
    existing_user = User.query.filter_by(email=data['email']).first()
    if existing_user:
        return jsonify({"message": "Email already registered"}), 400
    
    hashed_password = generate_password_hash(data['password'], method='sha256')
    user = User(
        name=data['name'],
        email=data['email'],
        password=hashed_password,
        learning_style=data.get('learning_style', ''),
        target_gpa=data.get('target_gpa', 0),
        career_goal=data.get('career_goal', '')
    )
    db.session.add(user)
    db.session.commit()
    return jsonify({"message": "User registered successfully"}), 201

@auth_bp.route('/login', methods=['POST'])
def login():
    data = request.json
    user = User.query.filter_by(email=data['email']).first()
    if not user or not check_password_hash(user.password, data['password']):
        return jsonify({"message": "Invalid credentials"}), 401
    return jsonify({
        "message": "Login successful",
        "user": {
            "id": user.id,
            "name": user.name,
            "email": user.email,
            "learning_style": user.learning_style,
            "target_gpa": user.target_gpa,
            "career_goal": user.career_goal
        }
    })