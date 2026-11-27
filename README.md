# Resume Information Extractor & Role Screener

A lightweight Flask-based Applicant Tracking System (ATS) utility that extracts candidate details from `.txt`, `.pdf`, and `.docx` resumes (or pasted text) and screens candidates against a target role and required skills.

## Features
- Extract candidate details from `.txt`, `.pdf`, and `.docx` files or pasted resume text
- Screen resumes against a target role and comma-separated skills with match score, verdict, matched skills, and missing skills

## Tech Stack
- Python, Flask
- `pypdf`, `python-docx`
- HTML, CSS, Bootstrap

## How to Run Locally
```bash
pip install -r requirements.txt
python app.py