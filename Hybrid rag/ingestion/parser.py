import fitz

from pathlib import Path

def extract_text_from_pdf(pdf_path: str) -> list[dict]:

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"pdf not found: {pdf_path}"
        )

    documents = []
    with fitz.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text=page.get_text("text").strip()
            if not text:
                continue
            documents.append(
                {
                    "text": text,
                    "page": page_number,
                    "source": pdf_path.name,

                }
            )

    return documents

    
