from ingestion.parser import extract_text_from_pdf

pages = extract_text_from_pdf(
    "data/pdfs/sample.pdf"
)

print("Total pages:", len(pages))

for page in pages[:2]:

    print("\nPage:", page["page"])

    print("Source:", page["source"])

    print("Text:", page["text"][:300])

    