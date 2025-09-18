from dotenv import load_dotenv
load_dotenv()

import streamlit as st
import google.generativeai as genai
import os
from PIL import Image, ImageEnhance, ImageFilter
import io
import base64
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import cv2
import numpy as np

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

def enhance_image(image, enhancement_type):
    """Apply image enhancements"""
    if enhancement_type == "Brightness":
        enhancer = ImageEnhance.Brightness(image)
        return enhancer.enhance(1.3)
    elif enhancement_type == "Contrast":
        enhancer = ImageEnhance.Contrast(image)
        return enhancer.enhance(1.2)
    elif enhancement_type == "Sharpness":
        enhancer = ImageEnhance.Sharpness(image)
        return enhancer.enhance(1.5)
    elif enhancement_type == "Color":
        enhancer = ImageEnhance.Color(image)
        return enhancer.enhance(1.2)
    return image

def generate_response(input_text, image=None, analysis_type="general"):
    """Generate AI response with specialized prompts"""
    try:
        model = genai.GenerativeModel('gemini-1.5-flash')
        
        # Specialized prompts based on analysis type
        prompts = {
            "general": input_text,
            "technical": f"""
            Provide a detailed technical analysis of this image:
            1. Image composition and quality
            2. Technical specifications (if visible)
            3. Objects and their relationships
            4. Color analysis and lighting
            5. Potential improvements or issues
            
            User Query: {input_text}
            """,
            "medical": f"""
            Analyze this medical/health-related image (Note: This is for educational purposes only, not medical diagnosis):
            1. Visible structures or conditions
            2. Notable features or abnormalities
            3. Educational insights
            4. Recommendations for professional consultation
            
            User Query: {input_text}
            """,
            "business": f"""
            Provide a business-focused analysis of this image:
            1. Commercial applications
            2. Market potential
            3. Brand analysis (if applicable)
            4. Business insights and opportunities
            5. Competitive analysis
            
            User Query: {input_text}
            """,
            "educational": f"""
            Provide an educational analysis suitable for learning:
            1. Key concepts illustrated
            2. Learning objectives
            3. Related topics to explore
            4. Questions for further study
            5. Real-world applications
            
            User Query: {input_text}
            """,
            "creative": f"""
            Provide a creative analysis of this image:
            1. Artistic elements and composition
            2. Creative inspiration and ideas
            3. Style and technique analysis
            4. Suggestions for creative projects
            5. Cultural or historical context
            
            User Query: {input_text}
            """
        }
        
        prompt = prompts.get(analysis_type, input_text)
        
        if image is not None:
            pil_image = Image.open(image)
            response = model.generate_content([prompt, pil_image])
        else:   
            response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error: {str(e)}"

def extract_image_metadata(image):
    """Extract and display image metadata"""
    try:
        pil_image = Image.open(image)
        metadata = {
            "Format": pil_image.format,
            "Mode": pil_image.mode,
            "Size": f"{pil_image.size[0]} x {pil_image.size[1]}",
            "Has Transparency": pil_image.mode in ('RGBA', 'LA'),
        }
        
        # Try to get EXIF data
        if hasattr(pil_image, '_getexif') and pil_image._getexif():
            exif = pil_image._getexif()
            if exif:
                metadata["EXIF Available"] = "Yes"
        
        return metadata
    except Exception as e:
        return {"Error": str(e)}

def analyze_image_colors(image):
    """Analyze dominant colors in the image"""
    try:
        pil_image = Image.open(image)
        # Convert to RGB if necessary
        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')
        
        # Get dominant colors (simplified approach)
        colors = pil_image.getcolors(maxcolors=256*256*256)
        if colors:
            # Sort by frequency and get top 5
            colors.sort(reverse=True)
            top_colors = colors[:5]
            
            color_data = []
            for count, color in top_colors:
                if isinstance(color, tuple) and len(color) >= 3:
                    hex_color = '#{:02x}{:02x}{:02x}'.format(color[0], color[1], color[2])
                    color_data.append({
                        'Color': hex_color,
                        'RGB': f"({color[0]}, {color[1]}, {color[2]})",
                        'Frequency': count
                    })
            
            return color_data
    except Exception as e:
        return [{"Error": str(e)}]

# Streamlit App Configuration
st.set_page_config(
    page_title="Smart Vision Analyzer",
    page_icon="👁️",
    layout="wide"
)

st.title("👁️ Smart Vision Analyzer")
st.markdown("### Advanced AI-Powered Image Analysis & Understanding")
st.markdown("Upload images for comprehensive analysis, enhancement, and insights across multiple domains.")

# Sidebar for analysis options
with st.sidebar:
    st.header("🎯 Analysis Options")
    
    analysis_type = st.selectbox(
        "Analysis Type",
        ["general", "technical", "medical", "business", "educational", "creative"]
    )
    
    st.header("🎨 Image Enhancement")
    enhancement_options = st.multiselect(
        "Apply Enhancements",
        ["Brightness", "Contrast", "Sharpness", "Color"]
    )
    
    st.header("📊 Analysis Features")
    show_metadata = st.checkbox("Show Image Metadata", value=True)
    show_colors = st.checkbox("Color Analysis", value=True)
    show_objects = st.checkbox("Object Detection", value=True)
    
    st.header("💾 Export Options")
    export_format = st.selectbox("Export Format", ["JSON", "CSV", "PDF Report"])

# Main content with tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(["🖼️ Image Analysis", "🔍 Detailed Insights", "🎨 Enhancement Tools", "📊 Analytics", "🤖 Batch Processing"])

with tab1:  # Main Image Analysis
    st.subheader("🖼️ Upload & Analyze Images")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Image upload
        uploaded_images = st.file_uploader(
            "📸 Upload Images",
            type=["jpg", "jpeg", "png", "bmp", "tiff"],
            accept_multiple_files=True,
            help="Upload one or more images for analysis"
        )
        
        if uploaded_images:
            # Image selection for analysis
            if len(uploaded_images) > 1:
                selected_image_idx = st.selectbox(
                    "Select image for analysis",
                    range(len(uploaded_images)),
                    format_func=lambda x: uploaded_images[x].name
                )
                selected_image = uploaded_images[selected_image_idx]
            else:
                selected_image = uploaded_images[0]
            
            # Display selected image
            image = Image.open(selected_image)
            
            # Apply enhancements if selected
            enhanced_image = image
            for enhancement in enhancement_options:
                enhanced_image = enhance_image(enhanced_image, enhancement)
            
            st.image(enhanced_image, caption=f"Selected Image: {selected_image.name}", width=600)
            
            # Analysis input
            user_input = st.text_area(
                "💬 What would you like to know about this image?",
                placeholder="Describe what you see, ask specific questions, or request detailed analysis...",
                height=100
            )
            
            # Analysis buttons
            col_analyze, col_detailed, col_compare = st.columns(3)
            
            with col_analyze:
                if st.button("🔍 Analyze Image", type="primary"):
                    if user_input.strip():
                        with st.spinner("🤖 Analyzing image..."):
                            # Convert enhanced image back to file-like object for analysis
                            img_buffer = io.BytesIO()
                            enhanced_image.save(img_buffer, format='PNG')
                            img_buffer.seek(0)
                            
                            response = generate_response(user_input, img_buffer, analysis_type)
                            
                            st.markdown("### 🤖 AI Analysis Results")
                            st.markdown(response)
                            
                            # Store analysis in session state
                            if 'analysis_history' not in st.session_state:
                                st.session_state.analysis_history = []
                            
                            st.session_state.analysis_history.append({
                                'image_name': selected_image.name,
                                'query': user_input,
                                'response': response,
                                'analysis_type': analysis_type,
                                'timestamp': datetime.now()
                            })
                    else:
                        st.warning("Please enter a question or request about the image.")
            
            with col_detailed:
                if st.button("📋 Detailed Report"):
                    with st.spinner("Generating detailed report..."):
                        detailed_prompt = f"""
                        Provide a comprehensive analysis report of this image including:
                        1. Overall description and context
                        2. Technical details and quality assessment
                        3. Objects, people, and elements identified
                        4. Colors, composition, and visual elements
                        5. Potential uses and applications
                        6. Interesting observations and insights
                        7. Suggestions for improvement or optimization
                        """
                        
                        img_buffer = io.BytesIO()
                        enhanced_image.save(img_buffer, format='PNG')
                        img_buffer.seek(0)
                        
                        detailed_response = generate_response(detailed_prompt, img_buffer, "technical")
                        
                        st.markdown("### 📋 Comprehensive Analysis Report")
                        st.markdown(detailed_response)
            
            with col_compare:
                if len(uploaded_images) > 1 and st.button("⚖️ Compare Images"):
                    st.markdown("### ⚖️ Image Comparison")
                    
                    # Show all uploaded images for comparison
                    cols = st.columns(min(len(uploaded_images), 3))
                    for i, img in enumerate(uploaded_images[:3]):
                        with cols[i]:
                            st.image(Image.open(img), caption=img.name, width=200)
                    
                    compare_prompt = "Compare these images and highlight their differences, similarities, and unique characteristics."
                    
                    # For simplicity, analyze the first two images
                    if len(uploaded_images) >= 2:
                        comparison_response = generate_response(
                            compare_prompt, 
                            uploaded_images[0], 
                            "technical"
                        )
                        st.markdown("### 📊 Comparison Results")
                        st.markdown(comparison_response)
    
    with col2:
        if uploaded_images:
            # Image metadata
            if show_metadata:
                st.markdown("### 📊 Image Information")
                metadata = extract_image_metadata(selected_image)
                for key, value in metadata.items():
                    st.text(f"{key}: {value}")
            
            # Color analysis
            if show_colors:
                st.markdown("### 🎨 Color Analysis")
                color_data = analyze_image_colors(selected_image)
                if color_data and 'Error' not in color_data[0]:
                    df_colors = pd.DataFrame(color_data)
                    st.dataframe(df_colors, use_container_width=True)
                    
                    # Color distribution chart
                    if len(color_data) > 1:
                        fig_colors = px.bar(
                            df_colors, 
                            x='Color', 
                            y='Frequency',
                            title="Dominant Colors",
                            color='Color',
                            color_discrete_map={row['Color']: row['Color'] for row in color_data}
                        )
                        st.plotly_chart(fig_colors, use_container_width=True)
            
            # Quick analysis options
            st.markdown("### ⚡ Quick Analysis")
            quick_options = [
                "What objects do you see?",
                "Describe the scene",
                "What's the mood/atmosphere?",
                "Any text visible?",
                "Suggest improvements"
            ]
            
            for option in quick_options:
                if st.button(f"💭 {option}"):
                    with st.spinner("Analyzing..."):
                        img_buffer = io.BytesIO()
                        enhanced_image.save(img_buffer, format='PNG')
                        img_buffer.seek(0)
                        
                        quick_response = generate_response(option, img_buffer, analysis_type)
                        st.info(quick_response)

with tab2:  # Detailed Insights
    st.subheader("🔍 Detailed Analysis Insights")
    
    if 'analysis_history' in st.session_state and st.session_state.analysis_history:
        # Analysis statistics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Analyses", len(st.session_state.analysis_history))
        with col2:
            analysis_types = [item['analysis_type'] for item in st.session_state.analysis_history]
            most_common = max(set(analysis_types), key=analysis_types.count)
            st.metric("Most Used Type", most_common.title())
        with col3:
            unique_images = len(set([item['image_name'] for item in st.session_state.analysis_history]))
            st.metric("Images Analyzed", unique_images)
        with col4:
            st.metric("Avg Query Length", f"{np.mean([len(item['query']) for item in st.session_state.analysis_history]):.0f} chars")
        
        # Analysis type distribution
        col1, col2 = st.columns(2)
        
        with col1:
            type_counts = pd.Series(analysis_types).value_counts()
            fig_types = px.pie(
                values=type_counts.values,
                names=type_counts.index,
                title="Analysis Types Distribution"
            )
            st.plotly_chart(fig_types, use_container_width=True)
        
        with col2:
            # Timeline of analyses
            dates = [item['timestamp'].strftime('%Y-%m-%d') for item in st.session_state.analysis_history]
            date_counts = pd.Series(dates).value_counts().sort_index()
            
            fig_timeline = px.line(
                x=date_counts.index,
                y=date_counts.values,
                title="Analysis Activity Over Time"
            )
            st.plotly_chart(fig_timeline, use_container_width=True)
        
        # Recent analyses
        st.markdown("### 📝 Recent Analysis History")
        for i, analysis in enumerate(st.session_state.analysis_history[-5:]):
            with st.expander(f"Analysis {len(st.session_state.analysis_history)-i}: {analysis['image_name']}"):
                st.write(f"**Query:** {analysis['query']}")
                st.write(f"**Type:** {analysis['analysis_type'].title()}")
                st.write(f"**Response:** {analysis['response'][:200]}...")
                st.write(f"**Date:** {analysis['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}")
    else:
        st.info("🔍 Analyze some images to see detailed insights here!")

with tab3:  # Enhancement Tools
    st.subheader("🎨 Image Enhancement & Processing Tools")
    
    if uploaded_images:
        selected_image = uploaded_images[0] if len(uploaded_images) == 1 else uploaded_images[st.selectbox("Select image", range(len(uploaded_images)), format_func=lambda x: uploaded_images[x].name)]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🖼️ Original Image")
            original_image = Image.open(selected_image)
            st.image(original_image, width=400)
        
        with col2:
            st.markdown("### ✨ Enhanced Image")
            
            # Enhancement controls
            brightness = st.slider("Brightness", 0.5, 2.0, 1.0, 0.1)
            contrast = st.slider("Contrast", 0.5, 2.0, 1.0, 0.1)
            sharpness = st.slider("Sharpness", 0.0, 3.0, 1.0, 0.1)
            color_saturation = st.slider("Color Saturation", 0.0, 2.0, 1.0, 0.1)
            
            # Apply enhancements
            enhanced = original_image
            enhanced = ImageEnhance.Brightness(enhanced).enhance(brightness)
            enhanced = ImageEnhance.Contrast(enhanced).enhance(contrast)
            enhanced = ImageEnhance.Sharpness(enhanced).enhance(sharpness)
            enhanced = ImageEnhance.Color(enhanced).enhance(color_saturation)
            
            st.image(enhanced, width=400)
            
            # Download enhanced image
            if st.button("💾 Download Enhanced Image"):
                img_buffer = io.BytesIO()
                enhanced.save(img_buffer, format='PNG')
                st.download_button(
                    label="📥 Download",
                    data=img_buffer.getvalue(),
                    file_name=f"enhanced_{selected_image.name}",
                    mime="image/png"
                )
        
        # Filters section
        st.markdown("### 🎭 Image Filters")
        
        filter_cols = st.columns(4)
        
        with filter_cols[0]:
            if st.button("🌫️ Blur"):
                blurred = original_image.filter(ImageFilter.BLUR)
                st.image(blurred, width=200)
        
        with filter_cols[1]:
            if st.button("🔍 Sharpen"):
                sharpened = original_image.filter(ImageFilter.SHARPEN)
                st.image(sharpened, width=200)
        
        with filter_cols[2]:
            if st.button("🎨 Edge Enhance"):
                edge_enhanced = original_image.filter(ImageFilter.EDGE_ENHANCE)
                st.image(edge_enhanced, width=200)
        
        with filter_cols[3]:
            if st.button("⚫ Grayscale"):
                grayscale = original_image.convert('L')
                st.image(grayscale, width=200)

with tab4:  # Analytics Dashboard
    st.subheader("📊 Vision Analytics Dashboard")
    
    if 'analysis_history' in st.session_state and st.session_state.analysis_history:
        # Performance metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Query complexity analysis
            query_lengths = [len(item['query']) for item in st.session_state.analysis_history]
            avg_length = np.mean(query_lengths)
            st.metric("Avg Query Complexity", f"{avg_length:.0f} characters")
            
            # Query length distribution
            fig_lengths = px.histogram(
                x=query_lengths,
                title="Query Length Distribution",
                labels={'x': 'Characters', 'y': 'Frequency'}
            )
            st.plotly_chart(fig_lengths, use_container_width=True)
        
        with col2:
            # Analysis type trends
            analysis_types = [item['analysis_type'] for item in st.session_state.analysis_history]
            type_df = pd.DataFrame({'Type': analysis_types})
            type_counts = type_df['Type'].value_counts()
            
            fig_radar = go.Figure(data=go.Scatterpolar(
                r=type_counts.values,
                theta=type_counts.index,
                fill='toself',
                name='Analysis Types'
            ))
            
            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True)
                ),
                title="Analysis Type Usage Pattern"
            )
            st.plotly_chart(fig_radar, use_container_width=True)
        
        with col3:
            # Usage patterns
            timestamps = [item['timestamp'] for item in st.session_state.analysis_history]
            hours = [ts.hour for ts in timestamps]
            hour_counts = pd.Series(hours).value_counts().sort_index()
            
            fig_usage = px.bar(
                x=hour_counts.index,
                y=hour_counts.values,
                title="Usage by Hour of Day",
                labels={'x': 'Hour', 'y': 'Analyses'}
            )
            st.plotly_chart(fig_usage, use_container_width=True)
        
        # Export analytics
        st.markdown("### 📤 Export Analytics")
        
        if st.button("📊 Generate Analytics Report"):
            analytics_data = {
                'total_analyses': len(st.session_state.analysis_history),
                'unique_images': len(set([item['image_name'] for item in st.session_state.analysis_history])),
                'analysis_types': dict(pd.Series(analysis_types).value_counts()),
                'avg_query_length': avg_length,
                'date_range': {
                    'start': min(timestamps).strftime('%Y-%m-%d'),
                    'end': max(timestamps).strftime('%Y-%m-%d')
                }
            }
            
            st.json(analytics_data)
            
            # Download option
            st.download_button(
                label="📥 Download Report (JSON)",
                data=json.dumps(analytics_data, indent=2),
                file_name=f"vision_analytics_{datetime.now().strftime('%Y%m%d')}.json",
                mime="application/json"
            )
    else:
        st.info("📊 Analyze some images to see analytics data!")

with tab5:  # Batch Processing
    st.subheader("🤖 Batch Image Processing")
    
    st.markdown("### 📁 Upload Multiple Images for Batch Analysis")
    
    batch_images = st.file_uploader(
        "Upload images for batch processing",
        type=["jpg", "jpeg", "png", "bmp"],
        accept_multiple_files=True,
        key="batch_upload"
    )
    
    if batch_images:
        st.info(f"📊 {len(batch_images)} images uploaded for batch processing")
        
        # Batch analysis options
        col1, col2 = st.columns(2)
        
        with col1:
            batch_analysis_type = st.selectbox(
                "Batch Analysis Type",
                ["Object Detection", "Scene Description", "Quality Assessment", "Color Analysis", "Text Extraction"]
            )
            
            batch_query = st.text_area(
                "Batch Analysis Query",
                "Analyze and describe what you see in this image",
                help="This query will be applied to all uploaded images"
            )
        
        with col2:
            processing_options = st.multiselect(
                "Processing Options",
                ["Generate Thumbnails", "Extract Metadata", "Color Analysis", "Quality Check"]
            )
            
            output_format = st.selectbox(
                "Output Format",
                ["Detailed Report", "Summary Table", "JSON Export", "CSV Export"]
            )
        
        if st.button("🚀 Start Batch Processing", type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            results = []
            
            for i, image in enumerate(batch_images):
                status_text.text(f"Processing {image.name}... ({i+1}/{len(batch_images)})")
                
                try:
                    # Analyze each image
                    response = generate_response(batch_query, image, batch_analysis_type.lower().replace(" ", "_"))
                    
                    result = {
                        'image_name': image.name,
                        'analysis': response,
                        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    }
                    
                    # Add metadata if requested
                    if "Extract Metadata" in processing_options:
                        result['metadata'] = extract_image_metadata(image)
                    
                    # Add color analysis if requested
                    if "Color Analysis" in processing_options:
                        result['colors'] = analyze_image_colors(image)
                    
                    results.append(result)
                    
                except Exception as e:
                    results.append({
                        'image_name': image.name,
                        'analysis': f"Error: {str(e)}",
                        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    })
                
                progress_bar.progress((i + 1) / len(batch_images))
            
            status_text.text("✅ Batch processing completed!")
            
            # Display results
            st.markdown("### 📊 Batch Processing Results")
            
            if output_format == "Summary Table":
                df_results = pd.DataFrame([
                    {
                        'Image': r['image_name'],
                        'Analysis Preview': r['analysis'][:100] + "..." if len(r['analysis']) > 100 else r['analysis'],
                        'Timestamp': r['timestamp']
                    } for r in results
                ])
                st.dataframe(df_results, use_container_width=True)
            
            elif output_format == "Detailed Report":
                for result in results:
                    with st.expander(f"📸 {result['image_name']}"):
                        st.write(f"**Analysis:** {result['analysis']}")
                        if 'metadata' in result:
                            st.write(f"**Metadata:** {result['metadata']}")
                        if 'colors' in result:
                            st.write(f"**Colors:** {result['colors']}")
                        st.write(f"**Processed:** {result['timestamp']}")
            
            # Export options
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("📥 Download JSON Report"):
                    json_data = json.dumps(results, indent=2)
                    st.download_button(
                        label="📄 Download JSON",
                        data=json_data,
                        file_name=f"batch_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                        mime="application/json"
                    )
            
            with col2:
                if st.button("📊 Download CSV Report"):
                    df_export = pd.DataFrame([
                        {
                            'Image Name': r['image_name'],
                            'Analysis': r['analysis'],
                            'Timestamp': r['timestamp']
                        } for r in results
                    ])
                    csv_data = df_export.to_csv(index=False)
                    st.download_button(
                        label="📊 Download CSV",
                        data=csv_data,
                        file_name=f"batch_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )

# Footer
st.markdown("---")
st.markdown("### 💡 Vision Analysis Tips")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    **📸 Image Quality:**
    - Use high-resolution images
    - Ensure good lighting
    - Avoid blurry images
    - Clear subject focus
    """)

with col2:
    st.markdown("""
    **🎯 Better Questions:**
    - Be specific in queries
    - Ask about particular elements
    - Request detailed analysis
    - Use context in questions
    """)

with col3:
    st.markdown("""
    **🔧 Analysis Types:**
    - Technical: Detailed specs
    - Medical: Educational only
    - Business: Commercial insights
    - Creative: Artistic analysis
    """)