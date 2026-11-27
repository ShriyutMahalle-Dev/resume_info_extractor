from flask import Flask, render_template, request
from extractor import ResumeExtractor, extract_text_from_upload

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def index():
    extracted_data = None
    error = None
    raw_text = ""
    role_title = ""
    required_skills = ""
    role_match = None

    if request.method == "POST":
        uploaded_file = request.files.get("resume_file")
        pasted_text = request.form.get("resume_text", "")
        role_title = request.form.get("role_title", "").strip()
        required_skills = request.form.get("required_skills", "").strip()

        raw_text, error = extract_text_from_upload(uploaded_file, pasted_text)

        if raw_text and not error:
            extractor = ResumeExtractor(raw_text)
            extracted_data = extractor.extract_all()
            role_match = extractor.score_against_role(
                required_skills_input=required_skills,
                role_title=role_title,
            )

    return render_template(
        "index.html",
        extracted_data=extracted_data,
        role_match=role_match,
        role_title=role_title,
        required_skills=required_skills,
        raw_text=raw_text,
        error=error,
    )


if __name__ == "__main__":
    app.run(debug=True)