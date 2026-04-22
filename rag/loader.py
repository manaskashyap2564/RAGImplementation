import re
from pypdf import PdfReader

def load_pdf(file_path: str):
    reader = PdfReader(file_path)
    pages = []
    for page_num, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            pages.append({
                "page_number": page_num + 1,
                "content": text
            })
    print(f"✅ Loaded {len(pages)} pages")
    return pages

def preprocess(pages: list):
    cleaned = []
    for page in pages:
        text = page["content"]
        text = re.sub(r'\n+', '\n', text)
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^\w\s\.\,\:\;\-\=\[\]\(\)\+\*\/]', '', text)
        text = text.strip()
        cleaned.append({
            "page_number": page["page_number"],
            "content": text
        })
    return cleaned
