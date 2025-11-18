import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import torch

# 1. Load Granite 3.3 2b-Instruct LLM from Hugging Face
GRANITE_MODEL = "ibm-granite/granite-3b-2b-instruct"  # Replace with actual model path
tokenizer = AutoTokenizer.from_pretrained(GRANITE_MODEL)
model = AutoModelForCausalLM.from_pretrained(GRANITE_MODEL, torch_dtype=torch.float16, device_map="auto")
pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=512)

# 2. PDF Text Extraction
def extract_text_from_pdf(pdf_bytes):
    doc = fitz.open("pdf", pdf_bytes)
    full_text = ""
    for page in doc:
        full_text += page.get_text()
    return full_text

# 3. Chunking and Embedding
embed_model = SentenceTransformer('all-MiniLM-L6-v2')
def chunk_text(text, chunk_size=512, overlap=64):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size-overlap):
        chunk = " ".join(words[i:i+chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks

def embed_chunks(chunks):
    return embed_model.encode(chunks, convert_to_numpy=True)

# 4. FAISS Index Build & Search
def build_faiss_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index

def search_index(query, chunks, index, k=3):
    q_emb = embed_model.encode([query])
    D, I = index.search(np.array(q_emb), k)
    results = [chunks[i] for i in I[0]]
    return results

# 5. LLM Answer Generation
def generate_answer(question, context):
    prompt = f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"
    output = pipe(prompt)[0]['generated_text']
    return output.replace(prompt, "").strip()

# 6. Gradio Interface Function
def qa_workflow(pdf_file, question):
    text = extract_text_from_pdf(pdf_file.read())
    chunks = chunk_text(text)
    embeddings = embed_chunks(chunks)
    index = build_faiss_index(embeddings)
    relevant_chunks = search_index(question, chunks, index)
    context = "\n".join(relevant_chunks)
    answer = generate_answer(question, context)
    return answer

iface = gr.Interface(
    fn=qa_workflow,
    inputs=[gr.File(label="Upload PDF"), gr.Textbox(label="Ask your question")],
    outputs=gr.Textbox(label="Answer"),
    title="Echoverse StudyMate",
    description="Conversational Q&A with your academic PDFs. Powered by Granite LLM and semantic search."
)

if __name__ == "__main__":
    iface.launch()
