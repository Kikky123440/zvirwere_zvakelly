#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import re


# In[2]:


# Set up the page
st.set_page_config(page_title="Disease Surveillance Dashboard", layout="wide")
st.title("Disease Surveillance Dashboard")
st.markdown("Filter data by district, week, and disease to visualize trends")


# In[3]:


# ifunction rekuloader dataaset so we can call it later and extracting macolums akakosha (feature engineering to avoid overfitting or underfitting)

@st.cache_data
def load_data():
    # Read the CSV data
    df = pd.read_csv("2023todate.csv")
    
    # Melt the dataframe to long format for easier filtering
    id_vars = ['periodname', 'organisationunitname']
    value_vars = [col for col in df.columns if col not in id_vars]
    
    df_long = df.melt(id_vars=id_vars, value_vars=value_vars, 
                      var_name='Disease', value_name='Cases')
    
    # Extract week number and year from periodname
    df_long['Week'] = df_long['periodname'].str.extract(r'Week (\d+)')
    df_long['Year'] = df_long['periodname'].str.extract(r'(\d{4})-\d{2}-\d{2}')
    
    # Convert week to integer and fill NaN values
    df_long['Week'] = df_long['Week'].fillna(0).astype(int)
    df_long['Year'] = df_long['Year'].fillna(2024).astype(int)
    
    # Extract district name (remove 'ha' prefix if present)
    df_long['District'] = df_long['organisationunitname'].str.replace('ha ', '', regex=False)
    
    # Clean disease names
    df_long['Disease'] = df_long['Disease'].str.replace('RDNS - ', '', regex=False)
    
    # Extract age group from disease name
    df_long['Age Group'] = df_long['Disease'].apply(
        lambda x: 'Under 5 Years' if 'Under 5' in x else '5 Years +' if '5 Years +' in x else 'Unknown')
    
    # Extract disease type
    df_long['Disease Type'] = df_long['Disease'].apply(
        lambda x: x.split(' Cases')[0].split(' Deaths')[0].split(' Tested')[0].split(' Suspected')[0].split(' Positive')[0])
    
    # Extract metric (Cases, Deaths, Tested, etc.)
    def extract_metric(disease_name):
        if 'Cases' in disease_name:
            return 'Cases'
        elif 'Deaths' in disease_name:
            return 'Deaths'
        elif 'Tested' in disease_name:
            return 'Tested'
        elif 'Suspected' in disease_name:
            return 'Suspected'
        elif 'Positive' in disease_name:
            return 'Positive'
        elif 'confirmed' in disease_name:
            return 'Confirmed'
        else:
            return 'Other'
    
    df_long['Metric'] = df_long['Disease'].apply(extract_metric)
    
    return df_long


# In[4]:


# Load the data neku caller function ratagadzira pamusoro apooo
df = load_data()

# Create filters in the sidebar
st.sidebar.header("Filter Data")


# In[5]:


# Load the data
df = load_data()

# Create filters in the sidebar
st.sidebar.header("Filter Data")

# District filter
districts = sorted(df['District'].unique())
selected_districts = st.sidebar.multiselect(
    "Select Districts", districts, default=["Chitungwiza District"])

# Week filter
weeks = sorted(df['Week'].unique())
selected_weeks = st.sidebar.multiselect(
    "Select Weeks", weeks, default=weeks[:5])

# Disease type filter
disease_types = sorted(df['Disease Type'].unique())
selected_diseases = st.sidebar.multiselect(
    "Select Disease Types", disease_types, default=["Malaria", "Diarrhoea"])

# Metric filter
metrics = sorted(df['Metric'].unique())
selected_metrics = st.sidebar.multiselect(
    "Select Metrics", metrics, default=["Cases"])

# Age group filter
age_groups = sorted(df['Age Group'].unique())
selected_age_groups = st.sidebar.multiselect(
    "Select Age Groups", age_groups, default=age_groups)


# In[6]:


# Apply filters
filtered_df = df[
    (df['District'].isin(selected_districts)) &
    (df['Week'].isin(selected_weeks)) &
    (df['Disease Type'].isin(selected_diseases)) &
    (df['Metric'].isin(selected_metrics)) &
    (df['Age Group'].isin(selected_age_groups))
]

# Display filtered data
st.subheader("Filtered Data")
st.dataframe(filtered_df, use_container_width=True)


# In[7]:


# Create tabs for different visualizations
tab1, tab2, tab3, tab4 = st.tabs(["Bar Charts", "Pie Charts", "Trend Analysis", "Heatmap"])

with tab1:
    st.subheader("Bar Charts")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Cases by District
        district_data = filtered_df.groupby('District')['Cases'].sum().reset_index()
        fig1 = px.bar(district_data, x='District', y='Cases', 
                     title="Cases by District")
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        # Cases by Disease
        disease_data = filtered_df.groupby('Disease Type')['Cases'].sum().reset_index()
        fig2 = px.bar(disease_data, x='Disease Type', y='Cases', 
                     title="Cases by Disease Type")
        st.plotly_chart(fig2, use_container_width=True)
    
    # Cases by Week
    week_data = filtered_df.groupby('Week')['Cases'].sum().reset_index()
    fig3 = px.bar(week_data, x='Week', y='Cases', 
                 title="Cases by Week")
    st.plotly_chart(fig3, use_container_width=True)

with tab2:
    st.subheader("Pie Charts")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Distribution by District
        district_pie_data = filtered_df.groupby('District')['Cases'].sum().reset_index()
        fig4 = px.pie(district_pie_data, values='Cases', names='District',
                     title="Case Distribution by District")
        st.plotly_chart(fig4, use_container_width=True)
    
    with col2:
        # Distribution by Disease
        disease_pie_data = filtered_df.groupby('Disease Type')['Cases'].sum().reset_index()
        fig5 = px.pie(disease_pie_data, values='Cases', names='Disease Type',
                     title="Case Distribution by Disease Type")
        st.plotly_chart(fig5, use_container_width=True)
    
    # Distribution by Age Group
    age_pie_data = filtered_df.groupby('Age Group')['Cases'].sum().reset_index()
    fig6 = px.pie(age_pie_data, values='Cases', names='Age Group',
                 title="Case Distribution by Age Group")
    st.plotly_chart(fig6, use_container_width=True)

with tab3:
    st.subheader("Trend Analysis")
    
    # Time trend of selected data
    trend_data = filtered_df.groupby(['Week', 'Disease Type'])['Cases'].sum().reset_index()
    
    fig7 = px.line(trend_data, x='Week', y='Cases', color='Disease Type',
                  title="Disease Trends Over Time",
                  labels={'Week': 'Week', 'Cases': 'Number of Cases'})
    st.plotly_chart(fig7, use_container_width=True)
    
    # Compare districts over time
    district_trend_data = filtered_df.groupby(['Week', 'District'])['Cases'].sum().reset_index()
    
    fig8 = px.line(district_trend_data, x='Week', y='Cases', color='District',
                  title="District Trends Over Time",
                  labels={'Week': 'Week', 'Cases': 'Number of Cases'})
    st.plotly_chart(fig8, use_container_width=True)

with tab4:
    st.subheader("Heatmap: Cases by District and Disease")
    
    # Create a heatmap of cases by district and disease
    heatmap_data = filtered_df.pivot_table(
        index='District', columns='Disease Type', values='Cases', aggfunc='sum'
    ).fillna(0)
    
    fig9 = px.imshow(heatmap_data, aspect="auto",
                    title="Cases by District and Disease Type",
                    labels=dict(x="Disease Type", y="District", color="Cases"))
    st.plotly_chart(fig9, use_container_width=True)


# In[8]:


# Summary statistics
st.subheader("Summary Statistics")
col1, col2, col3, col4 = st.columns(4)

total_cases = filtered_df['Cases'].sum()
avg_cases = filtered_df['Cases'].mean()
max_cases = filtered_df['Cases'].max()
num_records = len(filtered_df)

col1.metric("Total Cases", f"{total_cases:,}")
col2.metric("Average Cases", f"{avg_cases:,.1f}")
col3.metric("Max Cases", f"{max_cases:,}")
col4.metric("Records", f"{num_records:,}")


# In[9]:


# Show raw data option
if st.checkbox("Show Raw Data"):
    st.subheader("Raw Data")
    st.dataframe(df, use_container_width=True)


# In[10]:


# Footer
st.markdown("---")
st.markdown("Disease Surveillance Dashboard | Powered by Python and Streamlit")


# In[ ]:




