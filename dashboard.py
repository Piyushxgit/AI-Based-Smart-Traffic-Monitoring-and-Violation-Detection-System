import streamlit as st
import pandas as pd
import os

st.set_page_config(layout="wide", page_title="Smart Traffic Control")

st.title("🚦 AI Traffic Enforcement Dashboard")
st.markdown("Live command center for monitoring automated traffic violations.")

if st.button("🔄 Refresh Live Data"):
    st.rerun()

if os.path.exists("violation_log.csv"):
    df = pd.read_csv("violation_log.csv")
    
    if not df.empty:
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Violations Logged", len(df))
        
        # --- FIX 1: Safely calculate highest speed from the new 'Value' column ---
        speed_df = df[df['Violation_Type'] == 'Speeding']
        if not speed_df.empty:
            # Extract just the numbers from strings like "65 km/h"
            highest_speed = speed_df['Value'].str.extract(r'(\d+)').astype(float).max()[0]
            col2.metric("Highest Speed Detected", f"{int(highest_speed)} km/h")
        else:
            col2.metric("Highest Speed Detected", "N/A")
            
        col3.metric("Latest Offender ID", df.iloc[-1]['Vehicle_ID'])
        
        st.divider()

        st.subheader("Violation Database")
        st.dataframe(df, use_container_width=True)
        
        st.divider()

        st.subheader("Recent Evidence Snapshots")
        
        recent_df = df.tail(4).iloc[::-1] 
        
        cols = st.columns(4)
        for index, (col, row) in enumerate(zip(cols, recent_df.iterrows())):
            row_data = row[1]
            photo_path = row_data['Photo_File']
            
            with col:
                if os.path.exists(photo_path):
                    # --- FIX 2: Updated caption to reflect the new CSV columns ---
                    caption_text = f"ID {row_data['Vehicle_ID']} | {row_data['Violation_Type']}: {row_data['Value']} | Plate: {row_data['License_Plate']}"
                    st.image(photo_path, caption=caption_text)
                else:
                    st.warning("Image missing")
    else:
        st.info("System is running. Waiting for violations...")
else:
    st.warning("Database not found. Run the main AI script first.")