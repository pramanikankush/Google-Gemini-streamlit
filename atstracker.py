from dotenv import load_dotenv
import os
load_dotenv()

import streamlit as st
import fitz  # PyMuPDF
from PIL import Image
import google.generativeai as genai
import io
import base64

genai.configure(api_key=os.getenv("GENAI_API_KEY"))

def get_gemini_response(input, pdf_content, prompt):
    model = genai.GenerativeModel('gemini-pro-vision')
    response = model.generate_content([input, pdf_content[0], prompt])
    return response.text

def input_pdf_setup(uploaded_file):
    if uploaded_file is not None:
        # Convert PDF to image using PyMuPDF
        pdf_document = fitz.open(stream=uploaded_file.read(), filetype="pdf")
        first_page = pdf_document[0]
        
        # Convert page to image
        pix = first_page.get_pixmap()
        img_data = pix.tobytes("jpeg")
        
        pdf_parts = [
            {
                "mime_type": "image/jpeg",
                "data": base64.b64encode(img_data).decode()
            }
        ]
        pdf_document.close()
        return pdf_parts
    else:
        raise FileNotFoundError("No file uploaded")
    
st.set_page_config(page_title="ATS Tracker")
st.title("ATS Tracker")
st.markdown("Upload your resume and job description to see how well your resume matches the job requirements.")
uploaded_resume = st.file_uploader("Upload your Resume (PDF)", type=["pdf"])
uploaded_job_desc = st.text_area("Paste Job Description here",key="job_desc")

if uploaded_resume is not None:
    st.write("Resume uploaded successfully.")

submit1 = st.button("Analyze Resume")
submit2 = st.button("Suggest Improvements")
submit3 = st.button("Match Job Description")

input_prompt1 = """
You are an experienced Technical Human Resource Manager with a deep understanding of the tech field, including computer science, software engineering, data structures, algorithms, and databases. Your task is to review the provided resume against the job description. Please share your professional evaluation on whether the candidate's profile aligns with the role. Highlight the strengths and weaknesses of the applicant in relation to the specified job requirements.
"""

input_prompt3 = """
Share your professional evaluation on whether the candidate's profile aligns with the role. Highlight the strengths and weaknesses of the applicant in relation to the specified job requirements.
"""

if submit1:
    if uploaded_resume is not None and uploaded_job_desc is not None:
        pdf_content = input_pdf_setup(uploaded_resume)
        response = get_gemini_response(input_prompt1, pdf_content, uploaded_job_desc)
        st.subheader("The Response is")
        st.write(response)
    else:
        st.write("Please upload both Resume and Job Description.")
if submit2:
    if uploaded_resume is not None:
        pdf_content = input_pdf_setup(uploaded_resume)
        improvement_prompt = """
        You are an expert career coach and resume writer. Please review the provided resume and suggest specific improvements to enhance its effectiveness. Focus on areas such as formatting, content clarity, keyword optimization, and overall presentation to make the resume more appealing to potential employers.
        """
        response = get_gemini_response(improvement_prompt, pdf_content, "")
        st.subheader("Suggested Improvements")
        st.write(response)
    else:
        st.write("Please upload your Resume.")
if submit3:
    if uploaded_resume is not None and uploaded_job_desc is not None:
        pdf_content = input_pdf_setup(uploaded_resume)
        response = get_gemini_response(input_prompt3, pdf_content, uploaded_job_desc)
        st.subheader("The Response is")
        st.write(response)
    else:
        st.write("Please upload both Resume and Job Description.")