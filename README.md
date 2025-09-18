# AI-Powered Professional Tools Suite

A collection of advanced AI applications built with Google Gemini and Streamlit for professional development and productivity.

## 🚀 Applications

### 📄 Smart ATS Resume Analyzer (`smart_ats_analyzer.py`)
Advanced resume analysis tool with ATS compatibility scoring, keyword optimization, and professional insights.
- **Features**: ATS scoring, keyword analysis, skills assessment, improvement suggestions
- **Use Case**: Job seekers optimizing resumes for applicant tracking systems

### 🎤 AI Interview Coach (`ai_interview_coach.py`)
Comprehensive interview preparation platform with AI-powered practice sessions and feedback.
- **Features**: Mock interviews, question generation, performance analytics, real-time feedback
- **Use Case**: Interview preparation and skill development

### 👁️ Smart Vision Analyzer (`smart_vision_analyzer.py`)
Advanced image analysis tool with enhancement capabilities and batch processing.
- **Features**: Image enhancement, color analysis, batch processing, metadata extraction
- **Use Case**: Image analysis, quality assessment, and professional photo editing

### 📚 PDF Interview Assistant (`multiplepdfapp.py`)
RAG-based document analysis system for interview preparation and knowledge extraction.
- **Features**: PDF processing, Q&A system, interview question generation, document summarization
- **Use Case**: Study material analysis and interview preparation

### 🤖 Gemini Chat (`qachat.py`)
Interactive chat interface with Google Gemini AI for general conversations and assistance.
- **Features**: Real-time chat, conversation history, context awareness
- **Use Case**: General AI assistance and conversational AI

### 📸 Vision Chat (`vision.py`)
Basic image analysis tool with conversational AI capabilities.
- **Features**: Image upload, visual question answering, AI-powered insights
- **Use Case**: Quick image analysis and visual content understanding

### 📄 ATS Tracker (`atstracker.py`)
Original resume analysis tool with basic ATS functionality.
- **Features**: Resume analysis, job description matching, improvement suggestions
- **Use Case**: Basic resume optimization

## 🛠️ Setup & Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd g2
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Environment setup**
   - Create `.env` file
   - Add your Google API key: `GOOGLE_API_KEY=your_api_key_here`
   - Add Gemini API key: `GENAI_API_KEY=your_gemini_key_here`

4. **Run applications**
   ```bash
   streamlit run smart_ats_analyzer.py
   streamlit run ai_interview_coach.py
   streamlit run smart_vision_analyzer.py
   ```

## 📋 Requirements

- Python 3.8+
- Streamlit
- Google Generative AI
- PyMuPDF
- Plotly
- Pandas
- OpenCV
- LangChain

## 🔧 Configuration Files

- **`.env`**: Environment variables and API keys
- **`requirements.txt`**: Python dependencies
- **`.gitignore`**: Git ignore patterns
- **`README.md`**: Project documentation

## 🎯 Key Features

- **AI-Powered Analysis**: Advanced AI models for comprehensive analysis
- **Interactive UI**: Modern Streamlit interfaces with professional design
- **Data Visualization**: Charts and graphs for better insights
- **Batch Processing**: Handle multiple files efficiently
- **Export Capabilities**: Download reports in various formats
- **Performance Tracking**: Analytics and progress monitoring

## 🚀 Usage Examples

### Resume Analysis
```python
# Upload PDF resume and job description
# Get ATS score, keyword analysis, and improvement suggestions
```

### Interview Practice
```python
# Select job role and experience level
# Practice with AI-generated questions
# Receive detailed feedback and scoring
```

### Image Analysis
```python
# Upload images for analysis
# Apply enhancements and filters
# Extract insights and metadata
```

## 📊 Technologies Used

- **Frontend**: Streamlit
- **AI/ML**: Google Gemini, LangChain
- **Data Processing**: Pandas, NumPy
- **Visualization**: Plotly
- **Image Processing**: PIL, OpenCV
- **PDF Processing**: PyMuPDF, PyPDF2

## 🤝 Contributing

1. Fork the repository
2. Create feature branch
3. Make changes
4. Submit pull request

## 📝 License

This project is for educational and professional development purposes.

## 🔗 Contact

For questions or support, please create an issue in the repository.