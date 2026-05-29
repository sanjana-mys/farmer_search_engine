"""
Farmer Support Search Engine - Flask Application
Run: python app.py
"""
import os
from flask import Flask, render_template, send_from_directory

# Ensure the backend package is importable from project root
import sys
sys.path.insert(0, os.path.dirname(__file__))

from backend.models.database import init_db
from backend.routes.api import search_bp, admin_bp


def create_app():
    app = Flask(
        __name__,
        template_folder="frontend/templates",
        static_folder="frontend/static"
    )
    app.secret_key = os.environ.get("SECRET_KEY", "farmer-ir-secret-2024")

    # Initialize DB
    init_db()

    # Register blueprints
    app.register_blueprint(search_bp, url_prefix="/api")
    app.register_blueprint(admin_bp, url_prefix="/api/admin")

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/compare")
    def compare():
        return render_template("compare.html")

    @app.route("/admin")
    def admin():
        return render_template("admin.html")

    @app.route("/about")
    def about():
        return render_template("about.html")

    return app


if __name__ == "__main__":
    app = create_app()
    print("=" * 60)
    print("  Farmer Support Search Engine")
    print("  IR Models: BM25 | TF-IDF | Boolean Retrieval")
    print("  Visit: http://localhost:5000")
    print("=" * 60)
    app.run(debug=True, port=5001)
