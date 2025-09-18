from dotenv import load_dotenv
load_dotenv()

import streamlit as st
import google.generativeai as genai
import os
from PIL import Image

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
model = genai.GenerativeModel('gemini-1.5-flash')


def generate_response(input_text, image=None):
    if image is not None:
        pil_image = Image.open(image)
        response = model.generate_content([input_text, pil_image])
    else:   
        response = model.generate_content(input_text)
    return response.text

st.title("🤖 Gemini 1.5 Flash Vision Chat")
st.markdown("*Ask questions about images or have a regular conversation!*")

# Create two columns for better layout
col1, col2 = st.columns([2, 1])

with col1:
    user_input = st.text_input("💬 Your message:", placeholder="Ask something about the image or anything else...")
    
with col2:
    image_input = st.file_uploader("📸 Upload image:", type=["jpg", "jpeg", "png"])

# Display uploaded image
if image_input:
    st.image(image_input, caption="Uploaded Image", width=300)

if st.button("🚀 Send", type="primary"):
    if user_input:
        with st.spinner("Thinking..."):
            response = generate_response(user_input, image=image_input)
        
        st.markdown("### 🤖 Gemini Response:")
        st.markdown(response)
    else:
        st.warning("⚠️ Please enter a message.")