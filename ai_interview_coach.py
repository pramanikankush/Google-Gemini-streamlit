from dotenv import load_dotenv
import os
load_dotenv()

import streamlit as st
import google.generativeai as genai
import json
import random
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

def get_ai_response(prompt, context=""):
    """Get response from Gemini AI"""
    try:
        model = genai.GenerativeModel('gemini-1.5-flash')
        full_prompt = f"{context}\n\n{prompt}" if context else prompt
        response = model.generate_content(full_prompt)
        return response.text
    except Exception as e:
        return f"Error: {str(e)}"

def generate_interview_questions(role, experience_level, num_questions=5):
    """Generate tailored interview questions"""
    prompt = f"""
    Generate {num_questions} interview questions for a {role} position at {experience_level} level.
    Include a mix of:
    1. Technical questions (40%)
    2. Behavioral questions (30%)
    3. Situational questions (20%)
    4. Company culture fit questions (10%)
    
    Format as JSON with structure:
    {{
        "questions": [
            {{
                "id": 1,
                "question": "question text",
                "type": "technical/behavioral/situational/culture",
                "difficulty": "easy/medium/hard",
                "expected_answer_points": ["point1", "point2", "point3"]
            }}
        ]
    }}
    """
    return get_ai_response(prompt)

def evaluate_answer(question, user_answer, expected_points):
    """Evaluate user's answer and provide feedback"""
    prompt = f"""
    Evaluate this interview answer:
    
    Question: {question}
    User Answer: {user_answer}
    Expected Key Points: {expected_points}
    
    Provide evaluation with:
    1. Score (0-10)
    2. Strengths in the answer
    3. Areas for improvement
    4. Suggested better answer
    5. Communication tips
    
    Format as structured text with clear sections.
    """
    return get_ai_response(prompt)

def generate_mock_interview(role, duration_minutes=30):
    """Generate a complete mock interview session"""
    prompt = f"""
    Create a {duration_minutes}-minute mock interview for {role} position.
    Include:
    1. Opening questions (5 minutes)
    2. Technical deep-dive (15 minutes)
    3. Behavioral scenarios (8 minutes)
    4. Closing questions (2 minutes)
    
    Provide timing guidance and difficulty progression.
    """
    return get_ai_response(prompt)

# Streamlit App Configuration
st.set_page_config(
    page_title="AI Interview Coach",
    page_icon="🎤",
    layout="wide"
)

st.title("🎤 AI Interview Coach")
st.markdown("### Master Your Next Interview with AI-Powered Practice")
st.markdown("Get personalized interview questions, real-time feedback, and performance analytics.")

# Sidebar for configuration
with st.sidebar:
    st.header("🎯 Interview Setup")
    
    job_role = st.selectbox(
        "Select Job Role",
        ["Software Engineer", "Data Scientist", "Product Manager", "DevOps Engineer", 
         "Frontend Developer", "Backend Developer", "Full Stack Developer", 
         "Machine Learning Engineer", "Cloud Architect", "Cybersecurity Analyst"]
    )
    
    experience_level = st.selectbox(
        "Experience Level",
        ["Entry Level (0-2 years)", "Mid Level (3-5 years)", "Senior Level (6-10 years)", "Lead/Principal (10+ years)"]
    )
    
    interview_type = st.selectbox(
        "Interview Type",
        ["Technical Interview", "Behavioral Interview", "System Design", "Mixed Interview"]
    )
    
    st.header("⚙️ Settings")
    num_questions = st.slider("Number of Questions", 3, 15, 5)
    difficulty_level = st.selectbox("Difficulty", ["Easy", "Medium", "Hard", "Mixed"])
    
    # Performance tracking
    if 'interview_history' not in st.session_state:
        st.session_state.interview_history = []
    
    st.header("📊 Your Progress")
    if st.session_state.interview_history:
        avg_score = sum([session['avg_score'] for session in st.session_state.interview_history]) / len(st.session_state.interview_history)
        st.metric("Average Score", f"{avg_score:.1f}/10")
        st.metric("Sessions Completed", len(st.session_state.interview_history))

# Main content with tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(["🎯 Practice Questions", "🎤 Mock Interview", "📊 Performance", "💡 Tips & Prep", "🔄 Interview Simulator"])

with tab1:  # Practice Questions
    st.subheader("🎯 Individual Question Practice")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if st.button("🎲 Generate New Question", type="primary"):
            with st.spinner("Generating question..."):
                questions_json = generate_interview_questions(job_role, experience_level, 1)
                try:
                    questions_data = json.loads(questions_json)
                    if 'questions' in questions_data and questions_data['questions']:
                        question_data = questions_data['questions'][0]
                        st.session_state.current_question = question_data
                except:
                    # Fallback if JSON parsing fails
                    st.session_state.current_question = {
                        "question": questions_json,
                        "type": "general",
                        "difficulty": difficulty_level.lower()
                    }
        
        if 'current_question' in st.session_state:
            question_data = st.session_state.current_question
            
            st.markdown("### 📝 Current Question")
            st.info(f"**Type:** {question_data.get('type', 'general').title()} | **Difficulty:** {question_data.get('difficulty', 'medium').title()}")
            st.markdown(f"**Question:** {question_data['question']}")
            
            # Answer input
            user_answer = st.text_area(
                "Your Answer:",
                height=150,
                placeholder="Type your answer here... Take your time to think through your response."
            )
            
            col_submit, col_hint = st.columns(2)
            
            with col_submit:
                if st.button("📝 Submit Answer"):
                    if user_answer.strip():
                        with st.spinner("Evaluating your answer..."):
                            expected_points = question_data.get('expected_answer_points', [])
                            evaluation = evaluate_answer(question_data['question'], user_answer, expected_points)
                            
                            st.markdown("### 📊 Answer Evaluation")
                            st.markdown(evaluation)
                            
                            # Store in session for tracking
                            if 'answer_history' not in st.session_state:
                                st.session_state.answer_history = []
                            
                            st.session_state.answer_history.append({
                                'question': question_data['question'],
                                'answer': user_answer,
                                'evaluation': evaluation,
                                'timestamp': datetime.now()
                            })
                    else:
                        st.warning("Please provide an answer before submitting.")
            
            with col_hint:
                if st.button("💡 Get Hint"):
                    hint_prompt = f"Provide a helpful hint for answering this interview question without giving away the complete answer: {question_data['question']}"
                    hint = get_ai_response(hint_prompt)
                    st.info(f"💡 **Hint:** {hint}")
    
    with col2:
        st.markdown("### 🎯 Question Categories")
        categories = ["Technical Skills", "Problem Solving", "System Design", "Behavioral", "Leadership", "Communication"]
        
        for category in categories:
            if st.button(f"📚 {category}"):
                category_prompt = f"Generate a {category.lower()} interview question for {job_role} at {experience_level} level."
                question = get_ai_response(category_prompt)
                st.session_state.current_question = {
                    "question": question,
                    "type": category.lower(),
                    "difficulty": difficulty_level.lower()
                }
                st.rerun()

with tab2:  # Mock Interview
    st.subheader("🎤 Full Mock Interview Session")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.markdown("### 🚀 Start Mock Interview")
        
        interview_duration = st.selectbox("Interview Duration", ["15 minutes", "30 minutes", "45 minutes", "60 minutes"])
        
        if st.button("🎬 Start Mock Interview", type="primary"):
            with st.spinner("Preparing your mock interview..."):
                mock_interview = generate_mock_interview(job_role, int(interview_duration.split()[0]))
                st.session_state.mock_interview = mock_interview
                st.session_state.interview_started = True
                st.session_state.current_question_index = 0
        
        if 'interview_started' in st.session_state and st.session_state.interview_started:
            st.markdown("### 🎯 Mock Interview in Progress")
            st.markdown(st.session_state.mock_interview)
            
            # Interview controls
            col_pause, col_end = st.columns(2)
            
            with col_pause:
                if st.button("⏸️ Pause Interview"):
                    st.info("Interview paused. Click 'Resume' to continue.")
            
            with col_end:
                if st.button("🏁 End Interview"):
                    st.session_state.interview_started = False
                    st.success("Mock interview completed! Check the Performance tab for detailed analysis.")
    
    with col2:
        st.markdown("### ⏱️ Interview Timer")
        if 'interview_started' in st.session_state and st.session_state.interview_started:
            st.info("Interview in progress...")
            # In a real app, you'd implement a live timer here
        
        st.markdown("### 📋 Interview Checklist")
        checklist_items = [
            "Camera and microphone ready",
            "Quiet environment secured",
            "Resume and notes prepared",
            "Questions for interviewer ready",
            "Professional attire",
            "Stable internet connection"
        ]
        
        for item in checklist_items:
            st.checkbox(item)

with tab3:  # Performance Analytics
    st.subheader("📊 Performance Analytics")
    
    if 'answer_history' in st.session_state and st.session_state.answer_history:
        # Performance metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Questions Answered", len(st.session_state.answer_history))
        with col2:
            st.metric("Sessions Completed", len(st.session_state.interview_history))
        with col3:
            # Mock average score calculation
            avg_score = 7.5  # In real app, extract from evaluations
            st.metric("Average Score", f"{avg_score}/10")
        with col4:
            improvement = "+1.2"  # Mock improvement
            st.metric("Improvement", improvement, improvement)
        
        # Performance charts
        col1, col2 = st.columns(2)
        
        with col1:
            # Score trend over time
            dates = [datetime.now().strftime('%Y-%m-%d') for _ in range(10)]
            scores = [6.5, 7.0, 7.2, 7.8, 8.0, 7.5, 8.2, 8.5, 8.1, 8.7]
            
            fig_trend = px.line(
                x=dates[-5:], y=scores[-5:],
                title="Performance Trend",
                labels={'x': 'Date', 'y': 'Score'}
            )
            st.plotly_chart(fig_trend, use_container_width=True)
        
        with col2:
            # Question type performance
            question_types = ['Technical', 'Behavioral', 'Situational', 'Culture Fit']
            type_scores = [8.2, 7.5, 8.0, 7.8]
            
            fig_types = px.bar(
                x=question_types, y=type_scores,
                title="Performance by Question Type",
                labels={'x': 'Question Type', 'y': 'Average Score'}
            )
            st.plotly_chart(fig_types, use_container_width=True)
        
        # Recent answers review
        st.markdown("### 📝 Recent Answers Review")
        for i, answer_data in enumerate(st.session_state.answer_history[-3:]):
            with st.expander(f"Question {len(st.session_state.answer_history)-i}: {answer_data['question'][:50]}..."):
                st.write(f"**Your Answer:** {answer_data['answer']}")
                st.write(f"**Evaluation:** {answer_data['evaluation']}")
                st.write(f"**Date:** {answer_data['timestamp'].strftime('%Y-%m-%d %H:%M')}")
    else:
        st.info("📈 Start practicing to see your performance analytics here!")

with tab4:  # Tips & Preparation
    st.subheader("💡 Interview Tips & Preparation Guide")
    
    tip_category = st.selectbox(
        "Select Tip Category",
        ["General Interview Tips", "Technical Interview Prep", "Behavioral Questions", 
         "System Design", "Salary Negotiation", "Company Research"]
    )
    
    if st.button("🎯 Get Personalized Tips"):
        tip_prompt = f"""
        Provide comprehensive {tip_category.lower()} advice for a {job_role} interview at {experience_level} level.
        Include:
        1. Key preparation strategies
        2. Common mistakes to avoid
        3. Specific examples and frameworks
        4. Practice recommendations
        5. Day-of-interview tips
        """
        tips = get_ai_response(tip_prompt)
        st.markdown("### 📚 Personalized Tips")
        st.markdown(tips)
    
    # Common interview frameworks
    st.markdown("### 🎯 Interview Frameworks")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **STAR Method (Behavioral Questions):**
        - **S**ituation: Set the context
        - **T**ask: Describe your responsibility
        - **A**ction: Explain what you did
        - **R**esult: Share the outcome
        """)
        
        st.markdown("""
        **Technical Problem Solving:**
        1. Clarify requirements
        2. Think out loud
        3. Start with brute force
        4. Optimize step by step
        5. Test your solution
        """)
    
    with col2:
        st.markdown("""
        **System Design Approach:**
        1. Understand requirements
        2. Estimate scale
        3. Design high-level architecture
        4. Deep dive into components
        5. Address scalability & reliability
        """)
        
        st.markdown("""
        **Questions to Ask Interviewer:**
        - Team structure and collaboration
        - Growth opportunities
        - Technical challenges
        - Company culture
        - Success metrics
        """)

with tab5:  # Interview Simulator
    st.subheader("🔄 AI Interview Simulator")
    st.markdown("Experience a realistic interview with AI-powered conversation flow.")
    
    if 'simulator_active' not in st.session_state:
        st.session_state.simulator_active = False
    
    if not st.session_state.simulator_active:
        st.markdown("### 🚀 Start AI Interview Simulation")
        
        col1, col2 = st.columns(2)
        
        with col1:
            company_name = st.text_input("Company Name", "TechCorp Inc.")
            interviewer_style = st.selectbox(
                "Interviewer Style",
                ["Friendly & Supportive", "Professional & Direct", "Challenging & Rigorous"]
            )
        
        with col2:
            focus_areas = st.multiselect(
                "Focus Areas",
                ["Technical Skills", "Problem Solving", "Communication", "Leadership", "Culture Fit"],
                default=["Technical Skills", "Communication"]
            )
        
        if st.button("🎬 Start AI Simulation", type="primary"):
            st.session_state.simulator_active = True
            st.session_state.conversation_history = []
            
            # Initialize conversation
            intro_prompt = f"""
            You are an interviewer at {company_name} conducting a {interview_type.lower()} for a {job_role} position.
            Your style is {interviewer_style.lower()}.
            Focus on: {', '.join(focus_areas)}.
            
            Start the interview with a professional greeting and opening question.
            """
            
            intro_response = get_ai_response(intro_prompt)
            st.session_state.conversation_history.append(("Interviewer", intro_response))
            st.rerun()
    
    else:
        # Active simulation
        st.markdown("### 🎤 Live Interview Simulation")
        
        # Display conversation history
        for speaker, message in st.session_state.conversation_history:
            if speaker == "Interviewer":
                st.markdown(f"**🤵 Interviewer:** {message}")
            else:
                st.markdown(f"**👤 You:** {message}")
        
        # User input
        user_response = st.text_area("Your Response:", height=100, key="sim_response")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("📤 Send Response"):
                if user_response.strip():
                    st.session_state.conversation_history.append(("You", user_response))
                    
                    # Generate interviewer response
                    context = "\n".join([f"{speaker}: {msg}" for speaker, msg in st.session_state.conversation_history])
                    next_prompt = f"""
                    Continue the interview conversation. Based on the candidate's response, ask a relevant follow-up question or move to the next topic.
                    Keep the conversation natural and engaging.
                    
                    Conversation so far:
                    {context}
                    """
                    
                    interviewer_response = get_ai_response(next_prompt)
                    st.session_state.conversation_history.append(("Interviewer", interviewer_response))
                    st.rerun()
        
        with col2:
            if st.button("⏸️ Pause"):
                st.info("Simulation paused. Take your time to think.")
        
        with col3:
            if st.button("🏁 End Simulation"):
                st.session_state.simulator_active = False
                
                # Generate feedback
                feedback_prompt = f"""
                Provide comprehensive feedback on this interview simulation:
                
                Conversation:
                {chr(10).join([f"{speaker}: {msg}" for speaker, msg in st.session_state.conversation_history])}
                
                Include:
                1. Overall performance assessment
                2. Communication strengths
                3. Areas for improvement
                4. Specific recommendations
                5. Score (1-10)
                """
                
                feedback = get_ai_response(feedback_prompt)
                st.markdown("### 📊 Interview Simulation Feedback")
                st.markdown(feedback)

# Footer
st.markdown("---")
st.markdown("### 🎯 Quick Tips")
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    **Before Interview:**
    - Research the company
    - Practice common questions
    - Prepare your own questions
    - Test your tech setup
    """)

with col2:
    st.markdown("""
    **During Interview:**
    - Listen carefully
    - Think before answering
    - Ask for clarification
    - Show enthusiasm
    """)

with col3:
    st.markdown("""
    **After Interview:**
    - Send thank you email
    - Reflect on performance
    - Follow up appropriately
    - Continue practicing
    """)