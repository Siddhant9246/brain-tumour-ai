import streamlit as st
import numpy as np
import cv2
import os
from brain_tumor_system import BrainTumorEngine, generate_medical_report

def main():
    st.set_page_config(page_title="AI Brain Tumor System", layout="wide")

    st.title("🧠 Advanced Brain Tumor AI Analysis")
    st.markdown("Automated segmentation, growth tracking, and medical reporting.")

    @st.cache_resource
    def get_engine():
        # Attempt to load the user's existing model or use dummy U-Net
        return BrainTumorEngine(model_path='/Users/siddhantjaiswal/Downloads/braintumor/Braintumor.keras')

    engine = get_engine()

    # Sidebar for Uploads
    st.sidebar.header("Scan Upload")
    past_file = st.sidebar.file_uploader("Upload Past MRI", type=["jpg", "png", "jpeg"])
    current_file = st.sidebar.file_uploader("Upload Current MRI", type=["jpg", "png", "jpeg"])

    if current_file:
        # Process Current Scan
        with open("temp_curr.jpg", "wb") as f: f.write(current_file.getbuffer())
        curr_data = engine.analyze_scan("temp_curr.jpg")
        
        # Process Past Scan (optional)
        past_metrics = None
        if past_file:
            with open("temp_past.jpg", "wb") as f: f.write(past_file.getbuffer())
            past_result = engine.analyze_scan("temp_past.jpg")
            past_metrics = past_result['metrics']

        # Growth Comparison
        growth_data = engine.compare_growth(past_metrics, curr_data['metrics'])
        
        # Display Results
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("MRI Analysis View")
            # Visual Overlay
            overlay = curr_data['original'].copy()
            masks = curr_data['masks']
            overlay[masks['core'] == 1] = [255, 0, 0]   # Red Core
            overlay[masks['edema'] == 1] = [255, 255, 0] # Yellow Edema
            st.image(overlay, caption="Segmentation Overlay (Red: Core, Yellow: Edema)", use_column_width=True)

        with col2:
            st.subheader("Metrics & Localization")
            st.info(f"📍 **Anatomical Location:** {curr_data['location']}")
            st.success(f"📈 **Status:** {growth_data['status']}")
            
            st.write("---")
            m_col1, m_col2 = st.columns(2)
            m_col1.metric("Tumor Core Area", f"{curr_data['metrics']['core']:.1f}")
            m_col2.metric("Edema Area", f"{curr_data['metrics']['edema']:.1f}")
            
            st.metric("AI Confidence Score", f"{curr_data['metrics']['confidence']:.2%}")
            
            if curr_data['metrics']['confidence'] < 0.9 and curr_data['has_tumor']:
                st.warning("⚠️ **Low Confidence Prediction:** The AI is not fully certain about the tumor presence. Clinical review is strongly advised.")
            elif not curr_data['has_tumor']:
                st.info("✅ **Negative Finding:** No significant tumor core detected at the current threshold.")
            
            if past_file:
                st.write("---")
                st.write("**Longitudinal Trends**")
                t_col1, t_col2 = st.columns(2)
                t_col1.metric("Core Change", f"{growth_data['core_change']:.1f}%", delta=growth_data['core_change'], delta_color="inverse")
                t_col2.metric("Edema Change", f"{growth_data['edema_change']:.1f}%", delta=growth_data['edema_change'], delta_color="inverse")

        st.divider()
        st.subheader("Medical Analysis Report")
        report_text = generate_medical_report(curr_data, growth_data)
        st.markdown(report_text)
        st.download_button("Download Report (.md)", report_text, "tumor_report.md")

    else:
        st.warning("Please upload a 'Current MRI' scan in the sidebar to begin.")

if __name__ == "__main__":
    if st.runtime.exists():
        main()
    else:
        import sys
        from streamlit.web import cli as stcli
        sys.argv = ["streamlit", "run", os.path.realpath(__file__)]
        sys.exit(stcli.main())
