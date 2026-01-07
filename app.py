# import streamlit as st
# from pypdf import PdfReader

# st.title("📄 AI Document Chatbot")

# uploaded_file = st.file_uploader("Upload a PDF file", type="pdf")

# if uploaded_file is not None:
#     reader = PdfReader(uploaded_file)
#     text = ""

#     for page in reader.pages:
#         text += page.extract_text()

#     st.success("PDF uploaded successfully!")
#     st.write("📃 Extracted text (preview):")
#     st.write(text[:1000])  # show first 1000 characters
#

# import streamlit as st
# from pypdf import PdfReader
# from sentence_transformers import SentenceTransformer
# import faiss
# import numpy as np

# # ---------------- CONFIG ----------------
# st.set_page_config(page_title="AI PDF Tutor", layout="wide")
# st.title("📘 AI PDF Tutor")
# st.caption("Upload a PDF → Get notes → Ask doubts ✨")

# # ---------------- LOAD MODEL ----------------
# @st.cache_resource
# def load_model():
#     return SentenceTransformer("all-MiniLM-L6-v2")

# model = load_model()

# # ---------------- FUNCTIONS ----------------
# def extract_text(pdf):
#     reader = PdfReader(pdf)
#     text = ""
#     for page in reader.pages:
#         text += page.extract_text()
#     return text

# def chunk_text(text, size=500):
#     return [text[i:i+size] for i in range(0, len(text), size)]

# def build_vector_db(chunks):
#     embeddings = model.encode(chunks)
#     index = faiss.IndexFlatL2(embeddings.shape[1])
#     index.add(np.array(embeddings))
#     return index, embeddings

# def answer_question(question, chunks, index):
#     q_embed = model.encode([question])
#     _, I = index.search(np.array(q_embed), k=3)
#     context = "\n".join([chunks[i] for i in I[0]])
#     return context

# # ---------------- UI ----------------
# uploaded_file = st.file_uploader("📤 Upload your PDF", type="pdf")

# if uploaded_file:
#     with st.spinner("Reading PDF..."):
#         text = extract_text(uploaded_file)
#         chunks = chunk_text(text)
#         index, _ = build_vector_db(chunks)

#     st.success("✅ PDF processed successfully!")

#     # ---------- NOTES ----------
#     st.subheader("📝 Easy Notes")
#     notes = "\n\n".join(chunks[:5])
#     st.write(notes)

#     # ---------- Q&A ----------
#     st.subheader("💬 Ask a question from the PDF")
#     question = st.text_input("Type your doubt here 👇")

#     if question:
#         answer = answer_question(question, chunks, index)
#         st.info(answer)




import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# -------------------- Page Setup --------------------
st.set_page_config(page_title="DocuMentor", layout="wide")
st.title("🧑‍🏫 DocuMentor")

# -------------------- Load Model --------------------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# -------------------- Functions --------------------
def extract_text(pdf):
    reader = PdfReader(pdf)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

def chunk_text(text, size=350):
    sentences = text.split(". ")
    chunks = []
    current = ""

    for s in sentences:
        if len(current) + len(s) < size:
            current += s + ". "
        else:
            chunks.append(current.strip())
            current = s + ". "

    if current:
        chunks.append(current.strip())

    return chunks


def build_vector_db(chunks):
    embeddings = model.encode(chunks, normalize_embeddings=True)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(np.array(embeddings))
    return index


def answer_question(question, chunks, index):
    q_embed = model.encode([question], normalize_embeddings=True)
    scores, I = index.search(np.array(q_embed), k=5)

    relevant_chunks = []
    for score, idx in zip(scores[0], I[0]):
        if score > 0.4:
            relevant_chunks.append(chunks[idx])

    if not relevant_chunks:
        return "❗ The document does not clearly contain an answer to this question."

    return "\n\n".join(relevant_chunks)


# -------------------- Session State --------------------
if "chat" not in st.session_state:
    st.session_state.chat = []

# -------------------- Upload PDF --------------------
uploaded_file = st.file_uploader("📤 Upload PDF", type="pdf")

if uploaded_file:
    text = extract_text(uploaded_file)
    chunks = chunk_text(text)
    index = build_vector_db(chunks)

    # -------------------- Layout --------------------
    left, right = st.columns([1, 1])

    # -------- LEFT : NOTES --------
    with left:
        st.subheader("📝 Short Notes")
        notes = "\n\n".join(chunks[:6])
        st.write(notes)

    # -------- RIGHT : CHAT --------
    with right:
        st.subheader("💬 Ask Doubts")

        question = st.text_input("Ask something from the PDF 👇")

        if question:
            answer = answer_question(question, chunks, index)
            st.session_state.chat.append((question, answer))

        # Display chat history
        for q, a in st.session_state.chat:
            st.markdown(f"**🧑 You:** {q}")
            st.markdown(f"**🤖 AI:** {a}")
            st.markdown("---")



# import streamlit as st
# from pypdf import PdfReader
# from sentence_transformers import SentenceTransformer
# import faiss
# import numpy as np

# # ---------------- PAGE CONFIG ----------------
# st.set_page_config(page_title="AI PDF Tutor", layout="wide")
# st.title("📘 AI PDF Tutor")
# st.caption("Learn visually • Ask doubts freely • Enjoy studying 😊")

# # ---------------- LOAD MODEL ----------------
# @st.cache_resource
# def load_model():
#     return SentenceTransformer("all-MiniLM-L6-v2")

# model = load_model()

# # ---------------- FUNCTIONS ----------------
# def extract_text(pdf):
#     reader = PdfReader(pdf)
#     return " ".join(page.extract_text() for page in reader.pages)

# def chunk_text(text, size=500):
#     return [text[i:i+size] for i in range(0, len(text), size)]

# def build_vector_db(chunks):
#     embeddings = model.encode(chunks)
#     index = faiss.IndexFlatL2(embeddings.shape[1])
#     index.add(np.array(embeddings))
#     return index

# def answer_question(question, chunks, index):
#     q_embed = model.encode([question])
#     _, I = index.search(np.array(q_embed), k=3)
#     return "\n\n".join([chunks[i] for i in I[0]])

# # ---------------- SESSION ----------------
# if "chat" not in st.session_state:
#     st.session_state.chat = []

# # ---------------- UPLOAD ----------------
# uploaded_file = st.file_uploader("📤 Upload your PDF", type="pdf")

# if uploaded_file:
#     text = extract_text(uploaded_file)
#     chunks = chunk_text(text)
#     index = build_vector_db(chunks)

#     left, right = st.columns([1.1, 1])

#     # ================= LEFT PANEL =================
#     with left:
#         st.subheader("📝 Smart Notes")

#         st.markdown("""
#         ### 📌 Key Points
#         - 📖 Topic explained in **simple language**
#         - ✂️ Important ideas only (no overload)
#         - 🎯 Exam & understanding focused
#         """)

#         st.markdown("### 🔄 Concept Flow")
#         st.markdown("""
#         ```text
#         📄 PDF Content
#               ↓
#         🧠 Important Concepts
#               ↓
#         ✂️ Short Notes
#               ↓
#         💡 Easy Understanding
#         ```
#         """)

#         st.markdown("### 🧠 Mini Summary")
#         st.success(chunks[0][:600] + "...")

#         st.markdown("### 😊 Study Tip")
#         st.info("Read notes ➜ Ask doubts ➜ Revise ➜ You’ll remember better!")

#     # ================= RIGHT PANEL =================
#     with right:
#         st.subheader("💬 Ask Your Doubts")

#         question = st.text_input("Type your question here 👇")

#         if question:
#             answer = answer_question(question, chunks, index)
#             st.session_state.chat.append((question, answer))

#         for q, a in st.session_state.chat:
#             st.markdown(f"**🧑 You:** {q}")
#             st.markdown(f"**🤖 AI:** {a}")
#             st.markdown("---")




# import streamlit as st
# from pypdf import PdfReader
# from sentence_transformers import SentenceTransformer
# import faiss
# import numpy as np

# # ---------------- PAGE SETUP ----------------
# st.set_page_config(page_title="AI PDF Learning Assistant", layout="wide")
# st.title("📘 AI PDF Learning Assistant")
# st.caption("Visual notes • Interactive learning • Doubt clarification")

# # ---------------- LOAD MODEL ----------------
# @st.cache_resource
# def load_model():
#     return SentenceTransformer("all-MiniLM-L6-v2")

# model = load_model()

# # ---------------- FUNCTIONS ----------------
# def extract_text(pdf):
#     reader = PdfReader(pdf)
#     return " ".join(page.extract_text() for page in reader.pages)

# def chunk_text(text, size=450):
#     return [text[i:i+size] for i in range(0, len(text), size)]

# def build_vector_db(chunks):
#     embeddings = model.encode(chunks)
#     index = faiss.IndexFlatL2(embeddings.shape[1])
#     index.add(np.array(embeddings))
#     return index

# def answer_question(question, chunks, index):
#     q_embed = model.encode([question])
#     _, I = index.search(np.array(q_embed), k=3)
#     return "\n\n".join([chunks[i] for i in I[0]])

# # ---------------- SESSION ----------------
# if "chat" not in st.session_state:
#     st.session_state.chat = []

# # ---------------- UPLOAD ----------------
# uploaded_file = st.file_uploader("📤 Upload PDF", type="pdf")

# if uploaded_file:
#     text = extract_text(uploaded_file)
#     chunks = chunk_text(text)
#     index = build_vector_db(chunks)

#     left, right = st.columns([1.2, 1])

#     # ================= LEFT PANEL =================
#     with left:
#         st.subheader("📝 Short Notes")

#         st.markdown("### 📖 Concept Summary")
#         st.write(chunks[0])
#         st.write(chunks[1])

#         # ---------- FLOW ----------
#         st.markdown("### 🔄 Learning Flow")
#         st.code(
#             "PDF → Important Concepts → Short Notes → Questions → Revision",
#             language="text"
#         )

#         # ---------- FLASHCARDS ----------
#         st.markdown("### 🧠 Flashcards")

#         flashcard_index = st.selectbox(
#             "Select a concept",
#             range(1, min(6, len(chunks)) + 1)
#         )

#         st.markdown("**Question:** Explain this concept")
#         if st.button("Show Answer"):
#             st.success(chunks[flashcard_index - 1])

#         # ---------- QUIZ ----------
#         st.markdown("### 🎯 Quick Quiz")

#         quiz_text = chunks[2]
#         correct_answer = quiz_text[:80]

#         options = [
#             correct_answer,
#             "This topic discusses an unrelated concept",
#             "This section focuses on definitions only",
#             "This is not explained in the document"
#         ]

#         user_choice = st.radio(
#             "What best describes this section?",
#             options
#         )

#         if st.button("Submit Answer"):
#             if user_choice == correct_answer:
#                 st.success("✅ Correct! Well understood.")
#             else:
#                 st.error("❌ Not quite. Review the notes and try again.")

#     # ================= RIGHT PANEL =================
#     with right:
#         st.subheader("💬 Ask Questions from the PDF")

#         question = st.text_input("Type your question here")

#         if question:
#             answer = answer_question(question, chunks, index)
#             st.session_state.chat.append((question, answer))

#         for q, a in st.session_state.chat:
#             st.markdown(f"**You:** {q}")
#             st.markdown(f"**Answer:** {a}")
#             st.markdown("---")
