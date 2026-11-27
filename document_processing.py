import pymupdf
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

doc = pymupdf.open(r"manuals\44147c.pdf")
doc_name = "44147c.pdf"

metadata = {
    "Name": 'SONY REON POCKET RNPK-5 HELP MANUAL',
    "Length": len(doc),
    "Product": 'Air conditioner',
    "Language": 'Eng'
}

chunks = []

def get_text(doc):
    for page_num, page in enumerate(doc):
        text = page.get_text()
        print(f"\n--- Page {page_num + 1} ---")
        print(text)

        for chunk_num, text_chunk in enumerate(chunk_text(text)):
            chunks.append({
                "text": text_chunk,
                "page": page_num,
                "chunk": chunk_num
            })

def get_images(doc, doc_name):
    for page_num, page in enumerate(doc):
        for img_num, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            image = doc.extract_image(xref)

            filename = (
                f"doc_name-{doc_name}_"
                f"page{page_num + 1}_"
                f"image{img_num + 1}."
                f"{image['ext']}"
            )

            with open(f"extracted_images/{filename}", "wb") as f:
                f.write(image['image'])

def chunk_text(text, chunk_size=400, overlap=80):
    words = text.split()
    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):
        chunk = words[start:start + chunk_size]

        if chunk:
            chunks.append(" ".join(chunk))

    return chunks

def embed_chunks():
    texts = [chunk["Text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    print(embeddings.size)

get_text(doc)
get_images(doc, doc_name)
embed_chunks()
print(metadata)


doc.close()