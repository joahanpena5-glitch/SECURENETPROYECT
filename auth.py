# auth.py
from flask import session, redirect, url_for, render_template, request, flash
from functools import wraps

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "user" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated_function


def register_auth_routes(app):
    @app.route("/", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            username = request.form.get("username")
            password = request.form.get("password")

            if username == "admin" and password == "1234":
                session["user"] = username
                return redirect(url_for("dashboard"))
            else:
                flash("Usuario o contraseña incorrectos", "error")
                return render_template("login.html")

        return render_template("login.html")

    @app.route("/logout")
    def logout():
        session.pop("user", None)
        return redirect(url_for("login"))
