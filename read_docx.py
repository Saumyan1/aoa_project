#!/usr/bin/env python3
import sys
try:
    from docx import Document
except ImportError:
    print("python-docx not installed. Installing...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "python-docx"])
    from docx import Document

def read_docx(filename):
    try:
        doc = Document(filename)
        content = []
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                content.append(paragraph.text.strip())
        return content
    except Exception as e:
        print(f"Error reading document: {e}")
        return []

if __name__ == "__main__":
    filename = "PROJECT_SYNOPSIS_V_sem_AOA[1].docx"
    print(f"Attempting to read: {filename}")
    content = read_docx(filename)
    print(f"Found {len(content)} paragraphs")
    for i, line in enumerate(content):
        print(f"{i+1}: {line}")
