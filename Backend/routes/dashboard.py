from flask import Blueprint, jsonify
from models.user import User
from database import db

dashboard_bp = Blueprint('dashboard', __name__)

@dashboard_bp.route('/progress/<int:user_id>', methods=['GET'])
def progress(user_id):
    # For demo, returning dummy data
    user = User.query.get(user_id)
    if not user:
        return jsonify({"message": "User not found"}), 404

    progress_data = {
        "modules_completed": 5,
        "quizzes_taken": 3,
        "average_score": 78,
        "topics_completed": ["Math", "Python Basics", "Data Analysis"]
    }
    return jsonify({"user": user.name, "progress": progress_data})