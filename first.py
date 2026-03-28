import sys
import faiss
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader


# -------------------- PDF LOADER --------------------
def load_pdf_text(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text
    return text


# -------------------- TXT LOADER (NEW) --------------------
def load_txt_text(txt_path):
    with open(txt_path, "r", encoding="utf-8") as file:
        return file.read()


# -------------------- TEXT CHUNKING --------------------
def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap

    return chunks


# -------------------- EMBEDDING MODEL --------------------
embed_model = SentenceTransformer("all-MiniLM-L6-v2")


# -------------------- FAISS --------------------
def create_faiss_index(chunks):
    embeddings = embed_model.encode(chunks, convert_to_numpy=True)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    return index


# -------------------- LLM --------------------
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
llm = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")


# -------------------- RETRIEVAL --------------------
def retrieve_chunks(query, index, chunks, top_k=3):
    query_vector = embed_model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_vector, top_k)

    return [chunks[i] for i in indices[0]]


# -------------------- RAG --------------------
def rag_answer(question, retrieved_chunks):
    context = "\n\n".join(retrieved_chunks)

    prompt = f"""
Answer the question using ONLY the context below.
If the answer is not present, say "Answer not found in the document".

Context:
{context}

Question:
{question}
"""

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    output = llm.generate(**inputs, max_new_tokens=200)

    return tokenizer.decode(output[0], skip_special_tokens=True)


# -------------------- MAIN --------------------

# 🔹 FILE PATHS
pdf_path = r"c:\Users\abhis\Documents\Abhishek_Pandey.Resume.pdf"
txt_path = "data.txt"

# 1. Load PDF + TXT
pdf_text = load_pdf_text(pdf_path)
txt_text = load_txt_text(txt_path)

# 🔥 COMBINE BOTH
combined_text = pdf_text + "\n\n" + txt_text

# 2. Chunking
chunks = chunk_text(combined_text)

print(f"Total Chunks Created: {len(chunks)}")

# 3. FAISS
index = create_faiss_index(chunks)

print("\n PDF + TXT loaded. Ask questions (type 'exit' to quit)\n")

# 4. LOOP
while True:
    question = input("Ask Question: ")

    if question.lower() == "exit":
        print("Exiting... Goodbye ")
        break

    relevant_chunks = retrieve_chunks(question, index, chunks)

    answer = rag_answer(question, relevant_chunks)

    print("\nANSWER:")
    print(answer)
    print("\n" + "-"*50 )