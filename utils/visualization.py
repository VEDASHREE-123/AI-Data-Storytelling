import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

def generate_bar_chart(df, x_col, y_col):
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=df, x=x_col, y=y_col, ax=ax)
    plt.xticks(rotation=45)
    st.pyplot(fig)

def generate_line_chart(df, x_col, y_col):
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.lineplot(data=df, x=x_col, y=y_col, ax=ax, marker="o")
    plt.xticks(rotation=45)
    st.pyplot(fig)

def generate_histogram(df, col):
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(data=df, x=col, kde=True, ax=ax, color='skyblue')
    st.pyplot(fig)

def generate_scatter_plot(df, x_col, y_col):
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(data=df, x=x_col, y=y_col, ax=ax, s=100)
    plt.xticks(rotation=45)
    st.pyplot(fig)

def generate_box_plot(df, x_col, y_col):
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=df, x=x_col, y=y_col, ax=ax)
    plt.xticks(rotation=45)
    st.pyplot(fig)

def generate_pie_chart(df, col):
    fig, ax = plt.subplots(figsize=(8, 8))
    counts = df[col].value_counts()
    ax.pie(counts, labels=counts.index, autopct='%1.1f%%', startangle=90, colors=sns.color_palette("pastel"))
    ax.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.
    st.pyplot(fig)

def generate_correlation_heatmap(df):
    numeric_df = df.select_dtypes(include=['number'])
    if not numeric_df.empty and len(numeric_df.columns) > 1:
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax, linewidths=.5)
        st.pyplot(fig)
    else:
        st.error("Not enough numeric columns for a correlation heatmap.")
