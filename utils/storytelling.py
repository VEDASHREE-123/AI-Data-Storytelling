import pandas as pd

def generate_insights(df):
    insights = []
    numeric_cols = df.select_dtypes(include=['number']).columns
    
    if len(numeric_cols) > 0:
        for col in numeric_cols:
            max_val = df[col].max()
            mean_val = df[col].mean()
            
            # Check for categorical columns to add context
            str_cols = df.select_dtypes(include=['object']).columns
            if len(str_cols) > 0 and hasattr(df[col], 'idxmax'):
                max_idx = df[col].idxmax()
                try:
                    best_cat = df.loc[max_idx, str_cols[0]]
                    insights.append(f"Highest {col} was {max_val:.2f}, observed in {best_cat}.")
                except Exception:
                    insights.append(f"Highest {col} was {max_val:.2f}.")
            else:
                insights.append(f"Highest {col} was {max_val:.2f}.")
                
            insights.append(f"The average {col} is roughly {mean_val:.2f}.")
            
    return list(dict.fromkeys(insights)) # Deduplicate

def generate_story(df, insights):
    story = "### Recommended Data Narrative\n\n"
    story += "Based on our automated analysis of the dataset, here is the story your data is telling:\n\n"
    
    if len(df) > 0:
        story += f"The dataset contains a total of {len(df)} records. "
    
    if insights:
        story += "Several key patterns have emerged from the analysis. Specifically, "
        # Join first few insights for narrative flow
        top_insights = [ins.lower()[:-1] if ins.endswith('.') else ins.lower() for ins in insights[:3]]
        story += " and ".join(top_insights) + ". "
        
        story += "\n\n**What this means:**\n"
        story += "This indicates significant variations in your core metrics. You should focus on categories that achieved the maximum values to replicate their success, while uplifting the areas hovering around the average. By continually monitoring these trends, strategic adjustments can lead to sustained growth."
    else:
        story += "We couldn't detect significant numerical patterns to form a complex narrative. Ensure your dataset contains meaningful numerical and categorical values."
        
    return story
    
def chat_with_data(df, query):
    query = query.lower()
    
    # Simple NLP logic to answer data queries
    if "highest" in query or "max" in query or "most" in query:
        num_cols = df.select_dtypes(include='number').columns
        if len(num_cols) > 0:
            highest_col = num_cols[0]
            # Try to match column name from query
            for col in num_cols:
                if col.lower() in query:
                    highest_col = col
            max_val = df[highest_col].max()
            return f"The highest value for '{highest_col}' is {max_val}."
            
    elif "average" in query or "mean" in query:
        num_cols = df.select_dtypes(include='number').columns
        if len(num_cols) > 0:
            avg_col = num_cols[0]
            for col in num_cols:
                if col.lower() in query:
                    avg_col = col
            mean_val = df[avg_col].mean()
            return f"The average value for '{avg_col}' is {mean_val:.2f}."
            
    elif "count" in query or "how many" in query:
        return f"There are {len(df)} rows in the dataset."
        
    return "I am a basic AI assistant. Try asking about the 'highest' or 'average' of a specific metric (e.g., 'What is the highest Sales?')."
