import streamlit as st
import pandas as pd
import os

# Set up the webpage
st.set_page_config(layout="wide", page_title="Smart Traffic Control")

st.title("🚦 AI Traffic Enforcement Dashboard")
st.markdown("Live command center for monitoring automated speeding violations.")

# A button to refresh the data during your demo
if st.button("🔄 Refresh Live Data"):
    st.rerun()

# Check if the database exists yet
if os.path.exists("violation_log.csv"):
    # Read the CSV
    df = pd.read_csv("violation_log.csv")
    
    if not df.empty:
        # --- Top Row: Key Metrics ---
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Violations Logged", len(df))
        col2.metric("Highest Speed Detected", f"{df['Speed_kmh'].max()} km/h")
        col3.metric("Latest Offender ID", df.iloc[-1]['Vehicle_ID'])
        
        st.divider()

        # --- Middle Row: The Database ---
        st.subheader("Violation Database")
        st.dataframe(df, use_container_width=True)
        
        st.divider()

        # --- Bottom Row: Evidence Gallery ---
        st.subheader("Recent Evidence Snapshots")
        
        # Get the last 4 violations to display
        recent_df = df.tail(4).iloc[::-1] # Reverse order to show newest first
        
        cols = st.columns(4)
        for index, (col, row) in enumerate(zip(cols, recent_df.iterrows())):
            row_data = row[1]
            photo_path = row_data['Photo_File']
            
            with col:
                if os.path.exists(photo_path):
                    st.image(photo_path, caption=f"ID {row_data['Vehicle_ID']} | {row_data['Speed_kmh']} km/h | Plate: {row_data['License_Plate']}")
                else:
                    st.warning("Image missing")
    else:
        st.info("System is running. Waiting for violations...")
else:
    st.warning("Database not found. Run the main AI script first.")