from flask import Blueprint, jsonify
from models.user import User
from database import db

ai_bp = Blueprint('ai', __name__)

@ai_bp.route('/recommend/<int:user_id>', methods=['GET'])
def recommend(user_id):
    user = User.query.get(user_id)
    if not user:
        return jsonify({"message": "User not found"}), 404

    # Placeholder AI recommendations
    # Later we will replace this with ML model predictions
    recommendations = [
        {"topic": "Linear Algebra", "difficulty": "Medium", "resource": "Khan Academy Video"},
        {"topic": "Python Loops", "difficulty": "Easy", "resource": "YouTube Tutorial"},
        {"topic": "Data Analysis with Pandas", "difficulty": "Medium", "resource": "Coursera Course"}
    ]

    return jsonify({"user": user.name, "learning_style": user.learning_style, "recommendations": recommendations})