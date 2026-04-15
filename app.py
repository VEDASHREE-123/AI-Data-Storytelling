import streamlit as st
import pandas as pd
import io
from gtts import gTTS

from utils.analysis import get_summary_statistics, get_missing_values, get_data_types
from utils.visualization import (
    generate_bar_chart, generate_line_chart, generate_histogram,
    generate_scatter_plot, generate_box_plot, generate_pie_chart,
    generate_correlation_heatmap
)
from utils.storytelling import generate_insights, generate_story, chat_with_data
from models.prediction import predict_future_trends, get_available_models

st.set_page_config(page_title="AI Data Storytelling System", layout="wide", page_icon="🧠")

st.title("🧠 AI Data Storytelling System")
st.markdown("""
**Convert raw data into understandable insights and compelling stories.** 
Upload your dataset, and let our intelligent system analyze patterns, generate visualizations, 
and write human-like narratives for you.
""")

# Sidebar
st.sidebar.header("📁 1. Upload Data")
uploaded_file = st.sidebar.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx"])

if uploaded_file is not None:
    # Load data
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
            
        # Try to parse dates
        for col in df.columns:
            if 'date' in col.lower() or 'time' in col.lower():
                try:
                    df[col] = pd.to_datetime(df[col])
                except Exception:
                    pass
                    
        st.sidebar.success("File successfully uploaded and loaded!")
        
        # Tabs for different features
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
            "📊 Data Analysis", 
            "📈 Visualizations", 
            "🔮 Predictions", 
            "📖 AI Storytelling", 
            "💬 Chat with Data",
            "📄 Report Generation"
        ])
        
        with tab1:
            st.header("Automated Data Analysis")
            st.subheader("Data Preview")
            st.dataframe(df.head())
            
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Data Types")
                st.write(get_data_types(df))
            with col2:
                st.subheader("Missing Values")
                missing = get_missing_values(df)
                if missing:
                    st.write(missing)
                else:
                    st.success("No missing values found! ✅")
                    
            st.subheader("Summary Statistics")
            st.dataframe(get_summary_statistics(df))
            
        with tab2:
            st.header("Smart Visualization")
            num_cols = df.select_dtypes(include='number').columns.tolist()
            cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
            
            if num_cols:
                graph_type = st.selectbox("Select Graph Type", [
                    "Bar Chart", "Line Chart", "Scatter Plot", 
                    "Histogram", "Box Plot", "Pie Chart", "Correlation Heatmap"
                ])
                
                if graph_type == "Bar Chart":
                    if cat_cols:
                        x_col = st.selectbox("X-axis (Category)", cat_cols, key='bx')
                        y_col = st.selectbox("Y-axis (Number)", num_cols, key='by')
                        if st.button("Generate Bar Chart"):
                            generate_bar_chart(df, x_col, y_col)
                    else:
                        st.info("Need categorical columns for X-axis on Bar Chart.")
                        
                elif graph_type == "Line Chart":
                    x_col = st.selectbox("X-axis (Time/Category)", df.columns, key='lx')
                    y_col = st.selectbox("Y-axis (Number)", num_cols, key='ly')
                    if st.button("Generate Line Chart"):
                        generate_line_chart(df, x_col, y_col)
                        
                elif graph_type == "Scatter Plot":
                    x_col = st.selectbox("X-axis (Number)", num_cols, key='sx')
                    y_col = st.selectbox("Y-axis (Number)", num_cols, key='sy')
                    if st.button("Generate Scatter Plot"):
                        generate_scatter_plot(df, x_col, y_col)
                        
                elif graph_type == "Histogram":
                    col = st.selectbox("Select Column", num_cols, key='hc')
                    if st.button("Generate Histogram"):
                        generate_histogram(df, col)
                        
                elif graph_type == "Box Plot":
                    if cat_cols:
                        x_col = st.selectbox("X-axis (Category)", cat_cols, key='box_x')
                        y_col = st.selectbox("Y-axis (Number)", num_cols, key='box_y')
                    else:
                        st.info("No categorical columns detected. Using numerical variables.")
                        x_col = st.selectbox("X-axis (Number)", num_cols, key='box_x')
                        y_col = st.selectbox("Y-axis (Number)", num_cols, key='box_y')
                        
                    if st.button("Generate Box Plot"):
                        generate_box_plot(df, x_col, y_col)
                        
                elif graph_type == "Pie Chart":
                    if cat_cols:
                        col = st.selectbox("Select Category Column", cat_cols, key='pc')
                        if st.button("Generate Pie Chart"):
                            generate_pie_chart(df, col)
                    else:
                        st.warning("Need categorical columns to plot a Pie Chart.")
                        
                elif graph_type == "Correlation Heatmap":
                    if len(num_cols) > 1:
                        if st.button("Generate Heatmap"):
                            generate_correlation_heatmap(df)
                    else:
                        st.warning("Need at least two numerical columns to map correlations.")
            else:
                st.error("No numeric columns found for visualization.")

        with tab3:
            st.header("Machine Learning Prediction")
            st.markdown("Predict future trends using various Machine Learning models based on historical data patterns.")
            if num_cols:
                target_col = st.selectbox("Select Target Column to Predict", num_cols)
                
                # Check for datetime columns
                date_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
                time_col_options = ["None (use row index)"] + date_cols
                time_col = st.selectbox("Select Time Column (Optional)", time_col_options)
                
                t_col = time_col if time_col != "None (use row index)" else None
                
                # Model selection
                model_type = st.selectbox("Select Machine Learning Model", get_available_models())
                
                if st.button("Predict Future Trends"):
                    with st.spinner(f"Training {model_type} Model..."):
                        trend_text = predict_future_trends(df, target_col, t_col, model_type)
                        st.success(trend_text)
            else:
                st.warning("Numeric columns required for prediction.")

        with tab4:
            st.header("AI Story Generation 🔥")
            if st.button("Generate Insights & Story", use_container_width=True):
                with st.spinner("Analyzing data to create narrative..."):
                    insights = generate_insights(df)
                    
                    st.subheader("Key Insights 🧠")
                    for ins in insights:
                        st.markdown(f"🔸 {ins}")
                        
                    st.markdown("---")
                    
                    st.subheader("Automated Narrative 📖")
                    story = generate_story(df, insights)
                    st.markdown(story)
                    
                    # Voice Output
                    st.markdown("---")
                    st.subheader("Voice Output 🎙️")
                    clean_text = story.replace('#', '').replace('*', '')
                    tts = gTTS(text=clean_text, lang='en', slow=False)
                    
                    # Save to memory and play
                    sound_fp = io.BytesIO()
                    tts.write_to_fp(sound_fp)
                    st.audio(sound_fp, format='audio/mp3')
                        
        with tab5:
            st.header("Chat with Data 💬")
            st.markdown("Ask simple questions about your dataset (e.g., 'What is the highest Sales?').")
            
            user_q = st.text_input("Enter your question:")
            if st.button("Ask AI"):
                if user_q:
                    answer = chat_with_data(df, user_q)
                    st.info(f"**AI:** {answer}")
                else:
                    st.warning("Please enter a question.")
                    
        with tab6:
            st.header("Report Generation")
            st.write("Generate a comprehensive summary of findings as a downloadable document.")
            if st.button("Generate Executive Report"):
                report = f"# Executive Summary Report\n\n"
                report += f"**Rows Processed:** {len(df)}\n"
                report += f"**Variables Analyzed:** {len(df.columns)}\n\n"
                
                insights = generate_insights(df)
                if insights:
                    report += "## Key Metrics & Insights\n"
                    for ins in insights:
                        report += f"- {ins}\n"
                        
                report += "\n## Data Summary\n"
                report += df.describe().to_markdown()
                
                st.markdown(report)
                
                # Download button
                st.download_button(
                    label="📥 Download Report as Markdown",
                    data=report,
                    file_name="executive_report.md",
                    mime="text/markdown"
                )

    except Exception as e:
        st.error(f"Error parsing file: {e}")
else:
    st.info("👈 Please upload a dataset from the sidebar to get started.")
    
    st.markdown("""
    ---
    ### 🏆 Why use the AI Data Storytelling System?
    - 🔥 **No coding needed**: Upload and get insights instantly!
    - 🔥 **Automatic storytelling**: Converts dry numbers into readable narratives.
    - 🔥 **Future predictions**: Basic ML integrations to forecast trends.
    - 🔥 **Chat with Data & Voice Output**: Intelligent and accessible interactions.
    """)
