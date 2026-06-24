import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv
import os
import re
import nltk
from nltk.corpus import stopwords

# -----------------------------------
# PAGE CONFIG
# -----------------------------------

st.set_page_config(
    page_title="GenAI Support Assistant",
    page_icon="🤖",
    layout="wide"
)

# -----------------------------------
# CUSTOM CSS
# -----------------------------------

st.markdown("""
<style>

/* Main app background */
.stApp {
    background: linear-gradient(135deg, #f8fafc, #e0f2fe, #dbeafe);
    color: #0f172a;
}

/* Main content container */
.block-container {
    padding-top: 3rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

/* Header */
h1 {
    text-align: center;
    color: #0f172a !important;
    font-size: 46px !important;
    font-weight: 800 !important;
    margin-bottom: 10px;
}

/* Normal text */
p, label, span, div {
    color: #0f172a;
}

/* Subtitle */
.subtitle {
    text-align: center;
    font-size: 18px;
    color: #334155 !important;
    margin-bottom: 30px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #cbd5e1;
}

[data-testid="stSidebar"] * {
    color: #0f172a !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.9);
    border: 1px solid #cbd5e1;
    padding: 22px;
    border-radius: 18px;
    box-shadow: 0 8px 25px rgba(15, 23, 42, 0.08);
}

/* Metric label */
[data-testid="stMetricLabel"] {
    color: #475569 !important;
    font-size: 15px !important;
    font-weight: 600 !important;
}

/* Metric value */
[data-testid="stMetricValue"] {
    color: #0f172a !important;
    font-size: 36px !important;
    font-weight: 800 !important;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: rgba(255, 255, 255, 0.92);
    border: 1px solid #cbd5e1;
    border-radius: 18px;
    padding: 14px;
    margin-bottom: 12px;
}

/* Chat text */
[data-testid="stChatMessage"] * {
    color: #0f172a !important;
}

/* Chat input area */
[data-testid="stChatInput"] {
    background: #ffffff;
    border-radius: 18px;
    border: 1px solid #cbd5e1;
}

/* Chat input text */
textarea {
    color: #0f172a !important;
    background-color: #ffffff !important;
}

/* Expander */
.streamlit-expanderHeader {
    background-color: #ffffff;
    color: #0f172a !important;
    border-radius: 12px;
    font-weight: 700;
}

/* Expander content */
[data-testid="stExpander"] {
    background-color: rgba(255, 255, 255, 0.78);
    border-radius: 14px;
    border: 1px solid #cbd5e1;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #2563eb, #0891b2);
    color: white !important;
    border: none;
    border-radius: 12px;
    padding: 10px 22px;
    font-weight: 700;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #1d4ed8, #0e7490);
    color: white !important;
}

/* Radio buttons */
.stRadio label {
    color: #0f172a !important;
    font-weight: 600;
}

/* Divider */
hr {
    border-color: #cbd5e1;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------------
# LOAD ENV VARIABLES
# -----------------------------------

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

client = OpenAI(
    api_key=api_key
) if api_key else None

# -----------------------------------
# LOAD STOPWORDS
# -----------------------------------

try:
    stop_words = set(stopwords.words("english"))
except:
    nltk.download("stopwords")
    stop_words = set(stopwords.words("english"))

# -----------------------------------
# LOAD DOCUMENTATION
# -----------------------------------

try:
    with open("docs.txt", "r", encoding="utf-8") as file:
        documentation = file.read()
except FileNotFoundError:
    documentation = ""

# -----------------------------------
# NLP PREPROCESSING FUNCTION
# -----------------------------------

def preprocess_text(text):
    """
    This function performs basic NLP preprocessing:
    1. Lowercasing
    2. Removing special characters
    3. Tokenization
    4. Stopword removal
    """

    clean_text = text.lower()

    clean_text = re.sub(
        r"[^a-zA-Z0-9\s]",
        "",
        clean_text
    )

    tokens = clean_text.split()

    filtered_tokens = [
        word
        for word in tokens
        if word not in stop_words
    ]

    cleaned_text = " ".join(filtered_tokens)

    return clean_text, tokens, filtered_tokens, cleaned_text

# Process documentation
clean_text, tokens, filtered_tokens, cleaned_documentation = preprocess_text(documentation)

# -----------------------------------
# CHUNKING
# -----------------------------------

def create_chunks(text, chunk_size=500):
    chunks = []

    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i + chunk_size])

    return chunks

chunks = create_chunks(cleaned_documentation)

# -----------------------------------
# RETRIEVAL FUNCTION
# -----------------------------------

def get_relevant_context(question):
    """
    Finds the most relevant documentation chunk
    based on keyword overlap.
    """

    question_clean, question_tokens, question_filtered, question_text = preprocess_text(question)

    best_chunk = ""
    highest_score = 0

    for chunk in chunks:
        score = 0

        for word in question_filtered:
            if word in chunk:
                score += 1

        if score > highest_score:
            highest_score = score
            best_chunk = chunk

    if highest_score > 0:
        confidence = min(95, highest_score * 20)
        return best_chunk, confidence

    return "", 0

# -----------------------------------
# OPENAI RESPONSE FUNCTION
# -----------------------------------

def generate_ai_response(question, mode):
    """
    Sends user question to OpenAI.
    Uses documentation context when available.
    """

    relevant_context, confidence = get_relevant_context(question)

    if mode == "Documentation Support":
        system_prompt = f"""
You are a professional technical support assistant.

Use the internal documentation below when answering.

Internal Documentation:
{relevant_context}

Rules:
1. If the answer is in the documentation, answer using the documentation.
2. If the documentation does not contain the answer, say that the documentation does not include that information.
3. Use clear step-by-step instructions when possible.
4. Do not invent company-specific procedures.
"""
    else:
        system_prompt = f"""
You are a helpful AI assistant.

You can answer general questions like ChatGPT.

You also have access to internal technical documentation.

Relevant Internal Documentation:
{relevant_context}

Rules:
1. If the question is related to the documentation, use the documentation first.
2. If the documentation is not relevant, answer using general knowledge.
3. Be clear, professional, and helpful.
4. For technical explanations, use simple language and examples.
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": question
            }
        ],
        temperature=0.4
    )

    answer = response.choices[0].message.content

    return answer, confidence, relevant_context

# -----------------------------------
# SIDEBAR
# -----------------------------------

with st.sidebar:

    st.title("⚙️ Control Panel")

    mode = st.radio(
        "Choose Mode",
        [
            "General AI Chat",
            "Documentation Support"
        ]
    )

    if api_key:
        st.success("OpenAI API Key Loaded")
    else:
        st.error("OpenAI API Key Missing")

    st.divider()

    st.metric(
        "Original Words",
        len(tokens)
    )

    st.metric(
        "Filtered Words",
        len(filtered_tokens)
    )

    st.metric(
        "Chunks Created",
        len(chunks)
    )

    st.divider()

    st.info("""
Technologies Used:

Python  
Streamlit  
OpenAI API  
NLP Preprocessing  
Stopword Removal  
Document Chunking  
Prompt Engineering  
Chat History  
""")

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# -----------------------------------
# MAIN HEADER
# -----------------------------------

st.markdown(
    "<h1>🤖 GenAI Support Assistant</h1>",
    unsafe_allow_html=True
)

st.markdown(
    """
<p class="subtitle">
Ask general questions like ChatGPT or use documentation support mode for technical help.
</p>
""",
    unsafe_allow_html=True
)

st.divider()

# -----------------------------------
# ANALYTICS CARDS
# -----------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Words Processed",
        len(tokens)
    )

with col2:
    st.metric(
        "Cleaned Words",
        len(filtered_tokens)
    )

with col3:
    st.metric(
        "Document Chunks",
        len(chunks)
    )

st.divider()

# -----------------------------------
# SESSION STATE FOR CHAT HISTORY
# -----------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# -----------------------------------
# CHAT INPUT
# -----------------------------------

question = st.chat_input("Ask me anything...")

if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    if not api_key:
        answer = """
OpenAI API key is missing.

Please add your API key in the `.env` file:

OPENAI_API_KEY=your_api_key_here
"""
        confidence = 0
        relevant_context = ""

    else:
        try:
            with st.spinner("Thinking..."):
                answer, confidence, relevant_context = generate_ai_response(
                    question,
                    mode
                )

        except Exception as e:
            answer = f"""
Unable to generate response.

Possible reason:
Your OpenAI API billing or quota may not be active.

Error:
{str(e)}
"""
            confidence = 0
            relevant_context = ""

    with st.chat_message("assistant"):
        st.markdown(answer)

        if mode == "Documentation Support":
            st.caption(f"Documentation Match Confidence: {confidence}%")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

# -----------------------------------
# NLP DEBUG PANEL
# -----------------------------------

with st.expander("🔍 View NLP Processing Details"):

    st.subheader("Sample Cleaned Tokens")
    st.write(filtered_tokens[:50])

    st.subheader("Number of Chunks")
    st.write(len(chunks))

    st.subheader("Chunk Preview")
    st.write(chunks[:2])

    st.subheader("Original Documentation Preview")
    st.write(documentation[:1000])