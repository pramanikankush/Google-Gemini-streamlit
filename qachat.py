from dotenv import load_dotenv
load_dotenv()

import streamlit as st
import google.generativeai as genai
import os

# Configure the API once
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

def qachat(input_text):
    try:
        model = genai.GenerativeModel('gemini-1.5-flash')
        response = model.generate_content(input_text)
        return response.text if hasattr(response, "text") else str(response)
    except Exception as e:
        return f"Error: {e}"

st.title("🤖 Gemini 1.5 Flash Chat")
st.markdown("*Have a conversation with Gemini 1.5 Flash!*")

# Initialize session state keys
if "history" not in st.session_state:
    st.session_state.history = []  # list of {"role": "user"/"assistant", "text": ...}
if "input" not in st.session_state:
    st.session_state.input = ""
if "clear_input" not in st.session_state:
    st.session_state.clear_input = False

# If clear flag is set, reset the input BEFORE creating the widget
if st.session_state.clear_input:
    st.session_state.input = ""
    st.session_state.clear_input = False

col1, col2 = st.columns([9, 1])
with col1:
    user_input = st.text_input("💬 Your message:", placeholder="Ask me anything...", key="input")
with col2:
    if st.button("🧹 Clear"):
        st.session_state.history = []

if st.button("🚀 Send", type="primary"):
    if user_input:
        st.session_state.history.append({"role": "user", "text": user_input})
        with st.spinner("Thinking..."):
            assistant = qachat(user_input)
        st.session_state.history.append({"role": "assistant", "text": assistant})
        # set flag to clear the input on the next run (avoids modifying widget key after instantiation)
        st.session_state.clear_input = True
    else:
        st.warning("⚠️ Please enter a message.")

if st.session_state.history:
    st.markdown("### Chat history")
    for msg in st.session_state.history:
        if msg["role"] == "user":
            st.markdown(f"**You:** {msg['text']}")
        else:
            st.markdown(f"**Gemini:** {msg['text']}")
