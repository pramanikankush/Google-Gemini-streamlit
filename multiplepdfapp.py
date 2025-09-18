import streamlit as st
import google.generativeai as genai
from dotenv import load_dotenv
import os
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
import pickle
import time

# Load environment variables
load_dotenv()

# Configure Gemini API
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

def get_pdf_text(pdf_docs):
    """Extract text from uploaded PDF files"""
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text

def get_text_chunks(text):
    """Split text into chunks for processing"""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    chunks = text_splitter.split_text(text)
    return chunks

def get_vector_store(text_chunks):
    """Create and save vector store from text chunks"""
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")

def get_conversational_chain():
    """Create conversational chain for Q&A"""
    prompt_template = """
    Answer the question as detailed as possible from the provided context. If the answer is not in
    provided context, just say "answer is not available in the context". Don't provide wrong answer.
    
    Context:\n {context}?\n
    Question: \n{question}\n
    
    Answer:
    """
    
    model = ChatGoogleGenerativeAI(model="gemini-pro", temperature=0.3)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    chain = load_qa_chain(model, chain_type="stuff", prompt=prompt)
    return chain

def get_interview_chain():
    """Create specialized chain for interview questions"""
    prompt_template = """
    Based on the provided context, generate relevant interview questions and provide comprehensive answers.
    Focus on technical concepts, practical applications, and real-world scenarios.
    
    Context:\n {context}?\n
    Topic: \n{question}\n
    
    Generate 3-5 interview questions with detailed answers:
    """
    
    model = ChatGoogleGenerativeAI(model="gemini-pro", temperature=0.5)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    chain = load_qa_chain(model, chain_type="stuff", prompt=prompt)
    return chain

def user_input(user_question, mode="qa"):
    """Process user input and return response"""
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    
    try:
        new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
        docs = new_db.similarity_search(user_question)
        
        if mode == "interview":
            chain = get_interview_chain()
        else:
            chain = get_conversational_chain()
            
        response = chain({"input_documents": docs, "question": user_question}, return_only_outputs=True)
        return response["output_text"]
    except Exception as e:
        return f"Error processing question: {str(e)}"

def generate_summary(text_chunks):
    """Generate summary of uploaded documents"""
    model = genai.GenerativeModel('gemini-pro')
    sample_text = " ".join(text_chunks[:3])  # Use first 3 chunks for summary
    
    prompt = f"""
    Provide a comprehensive summary of the following document content:
    {sample_text[:5000]}
    
    Include:
    1. Main topics covered
    2. Key concepts
    3. Important points
    """
    
    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error generating summary: {str(e)}"

def main():
    st.set_page_config(
        page_title="PDF Interview Assistant",
        page_icon="📚",
        layout="wide"
    )
    
    st.header("📚 PDF Interview Assistant - RAG Based Q&A System")
    
    # Sidebar for file upload and processing
    with st.sidebar:
        st.title("📁 Document Processing")
        pdf_docs = st.file_uploader(
            "Upload PDF Files", 
            accept_multiple_files=True, 
            type=['pdf']
        )
        
        if st.button("Process Documents"):
            if pdf_docs:
                with st.spinner("Processing documents..."):
                    # Extract text
                    raw_text = get_pdf_text(pdf_docs)
                    
                    # Create chunks
                    text_chunks = get_text_chunks(raw_text)
                    
                    # Create vector store
                    get_vector_store(text_chunks)
                    
                    # Store chunks for summary
                    st.session_state.text_chunks = text_chunks
                    
                    st.success("Documents processed successfully!")
            else:
                st.error("Please upload at least one PDF file")
        
        # Document Statistics
        if 'text_chunks' in st.session_state:
            st.subheader("📊 Document Stats")
            st.write(f"Total chunks: {len(st.session_state.text_chunks)}")
            st.write(f"Files processed: {len(pdf_docs) if pdf_docs else 0}")
    
    # Main content area with tabs
    tab1, tab2, tab3, tab4 = st.tabs(["💬 Q&A Chat", "🎯 Interview Mode", "📋 Document Summary", "🔍 Quick Search"])
    
    with tab1:
        st.subheader("Ask Questions About Your Documents")
        
        # Chat history
        if 'chat_history' not in st.session_state:
            st.session_state.chat_history = []
        
        # Display chat history
        for i, (question, answer) in enumerate(st.session_state.chat_history):
            with st.expander(f"Q{i+1}: {question[:50]}..."):
                st.write(f"**Question:** {question}")
                st.write(f"**Answer:** {answer}")
        
        # Question input
        user_question = st.text_input("Enter your question:")
        
        if user_question:
            if os.path.exists("faiss_index"):
                with st.spinner("Generating answer..."):
                    response = user_input(user_question)
                    st.write("**Answer:**", response)
                    
                    # Add to chat history
                    st.session_state.chat_history.append((user_question, response))
            else:
                st.error("Please upload and process documents first!")
    
    with tab2:
        st.subheader("🎯 Interview Question Generator")
        st.write("Generate interview questions based on your documents")
        
        interview_topic = st.text_input("Enter topic for interview questions:")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("Generate Technical Questions"):
                if interview_topic and os.path.exists("faiss_index"):
                    with st.spinner("Generating interview questions..."):
                        response = user_input(f"Generate technical interview questions about {interview_topic}", mode="interview")
                        st.write(response)
                else:
                    st.error("Please enter a topic and ensure documents are processed!")
        
        with col2:
            if st.button("Generate Behavioral Questions"):
                behavioral_questions = [
                    "Tell me about a challenging project you worked on.",
                    "How do you handle tight deadlines?",
                    "Describe a time when you had to learn something new quickly.",
                    "How do you approach problem-solving?",
                    "What motivates you in your work?"
                ]
                
                st.write("**Common Behavioral Interview Questions:**")
                for i, q in enumerate(behavioral_questions, 1):
                    st.write(f"{i}. {q}")
    
    with tab3:
        st.subheader("📋 Document Summary")
        
        if st.button("Generate Summary"):
            if 'text_chunks' in st.session_state:
                with st.spinner("Generating summary..."):
                    summary = generate_summary(st.session_state.text_chunks)
                    st.write(summary)
            else:
                st.error("Please upload and process documents first!")
        
        # Key topics extraction
        if st.button("Extract Key Topics"):
            if os.path.exists("faiss_index"):
                topics_query = "What are the main topics and concepts covered in these documents?"
                with st.spinner("Extracting key topics..."):
                    topics = user_input(topics_query)
                    st.write("**Key Topics:**")
                    st.write(topics)
            else:
                st.error("Please process documents first!")
    
    with tab4:
        st.subheader("🔍 Quick Search")
        
        # Predefined quick searches
        st.write("**Quick Search Options:**")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("Find Definitions"):
                search_query = "What are the key definitions and terms explained in the documents?"
                if os.path.exists("faiss_index"):
                    result = user_input(search_query)
                    st.write(result)
        
        with col2:
            if st.button("Find Examples"):
                search_query = "What examples and case studies are mentioned in the documents?"
                if os.path.exists("faiss_index"):
                    result = user_input(search_query)
                    st.write(result)
        
        with col3:
            if st.button("Find Best Practices"):
                search_query = "What best practices and recommendations are mentioned in the documents?"
                if os.path.exists("faiss_index"):
                    result = user_input(search_query)
                    st.write(result)
        
        # Custom search
        st.write("**Custom Search:**")
        custom_search = st.text_input("Enter custom search query:")
        if custom_search and os.path.exists("faiss_index"):
            result = user_input(custom_search)
            st.write(result)
    
    # Footer
    st.markdown("---")
    st.markdown("**💡 Tips:**")
    st.markdown("- Upload multiple PDFs for comprehensive knowledge base")
    st.markdown("- Use specific questions for better answers")
    st.markdown("- Try the interview mode for practice questions")
    st.markdown("- Check document summary for overview")

if __name__ == "__main__":
    main()