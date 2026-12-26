
import os
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader
import chromadb


# Load environment variables
load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("GOOGLE_API_KEY not found in .env")


# Initialize Gemini client
client = genai.Client(api_key=api_key)


# Initialize ChromaDB
chroma_client = chromadb.PersistentClient(path="./chroma_db")

collection = chroma_client.get_or_create_collection(
    name="hospital_knowledge"
)


# Extract text from PDF
def extract_pdf_text(pdf_path):

    reader = PdfReader(pdf_path)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text() or ""
        text += page_text + "\n"

    return text


# Split text into chunks
def split_text(text, chunk_size=500, overlap=50):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# Create embeddings
def create_embedding(text):

    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text
    )

    embedding = result.embeddings[0].values

    return embedding


# Store chunks in ChromaDB
def store_chunks(chunks):

    for i, chunk in enumerate(chunks):

        embedding = create_embedding(chunk)

        collection.upsert(
            ids=[f"chunk_{i}"],
            documents=[chunk],
            embeddings=[embedding]
        )

    print("All chunks stored successfully!")


# Retrieve relevant chunks
def retrieve_chunks(question):

    question_embedding = create_embedding(question)

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=3
    )

    documents = results["documents"][0]

    return documents


# Generate answer using Gemini
def generate_answer(question, context):

    prompt = f"""
    You are a helpful hospital information assistant.

    Answer using ONLY the information in the context.

    If the answer is unavailable, say:
    "I don't have this information in the hospital documents."

    Context:
    {context}

    User Question:
    {question}

    Answer:
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text


# Main function
def main():

    print("AI RAG Assistant Started!")

    pdf_path = r"C:\Users\DELL\Desktop\rag\Bestway_Hospital_Knowledge_Base.pdf"

    # Step 1: Extract PDF text
    pdf_text = extract_pdf_text(pdf_path)

    if not pdf_text.strip():
        print("No readable text found in PDF!")
        return

    # Step 2: Split text
    chunks = split_text(pdf_text)

    print("Total chunks:", len(chunks))

    # Step 3: Store embeddings
    store_chunks(chunks)

    print("\nHospital RAG Assistant is ready!")
    print("Type 'exit' to stop.\n")

    # Step 4: Interactive question loop
    while True:

        question = input("Enter your question: ").strip()

        if question.lower() == "exit":
            print("Goodbye!")
            break

        if not question:
            print("Please enter a question.")
            continue

        # Step 5: Retrieve relevant information
        retrieved_data = retrieve_chunks(question)

        context = "\n".join(retrieved_data)

        # Step 6: Generate answer
        answer = generate_answer(question, context)

        print("\nAI Answer:", answer)
        print("\n" + "-" * 50)


if __name__ == "__main__":
    main()
