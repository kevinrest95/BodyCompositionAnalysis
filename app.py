import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import os
from cv_pipeline import process_images
from viz import (
    create_comparison_visualization,
    generate_metrics_table,
    create_summary_report
)
from metrics import calculate_region_metrics

def main():
    st.set_page_config(
        page_title="Body Composition Analyzer",
        page_icon="📊",
        layout="wide"
    )

    st.title("🏋️ Body Composition Analyzer")
    st.write("Upload two progress photos to compare body composition changes over time.")

    # Sidebar for settings
    with st.sidebar:
        st.header("Settings")
        mask_background = st.toggle("Mask background", value=True)
        use_tps = st.toggle("Use TPS warping", value=True)
        region_granularity = st.radio(
            "Region granularity",
            ["Basic", "Advanced"],
            index=0
        )
        
        st.divider()
        st.markdown("### How to Use")
        st.markdown("""
        1. Upload two full-body photos (front view)
        2. Ensure good lighting and similar poses
        3. Wear form-fitting clothing for best results
        4. Keep consistent distance from camera
        """)

    # File upload section
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Before")
        before_img = st.file_uploader("Upload 'Before' image", type=["jpg", "jpeg", "png"], key="before")
        if before_img:
            st.image(before_img, use_column_width=True)
    
    with col2:
        st.subheader("After")
        after_img = st.file_uploader("Upload 'After' image", type=["jpg", "jpeg", "png"], key="after")
        if after_img:
            st.image(after_img, use_column_width=True)

    # Process button
    if st.button("Analyze Progress", type="primary") and before_img and after_img:
        with st.spinner("Analyzing images..."):
            try:
                # Read and process images
                before_img.seek(0)
                after_img.seek(0)
                before = np.array(Image.open(before_img))
                after = np.array(Image.open(after_img))
                
                # Process images through the pipeline
                results = process_images(
                    before, 
                    after,
                    mask_background=mask_background,
                    use_tps=use_tps,
                    granularity=region_granularity.lower()
                )
                
                # Display results
                st.success("Analysis complete!")
                
                # Show comparison visualization
                st.subheader("Visual Comparison")
                comparison_fig = create_comparison_visualization(
                    results['before_processed'],
                    results['after_processed'],
                    results['contour_overlay'],
                    results['heatmap']
                )
                st.pyplot(comparison_fig)
                
                # Show metrics table
                st.subheader("Region Analysis")
                metrics_table = generate_metrics_table(results['region_metrics'])
                st.table(metrics_table)
                
                # Show summary
                st.subheader("Summary")
                summary = create_summary_report(
                    results['region_metrics'],
                    results['confidence'],
                    results['pose_similarity']
                )
                st.write(summary)
                
                # Export options
                st.download_button(
                    label="Save as PDF",
                    data=generate_pdf_report(results),
                    file_name="body_analysis_report.pdf",
                    mime="application/pdf"
                )
                
            except Exception as e:
                st.error(f"Error processing images: {str(e)}")
                st.exception(e)

def generate_pdf_report(results):
    """Generate a PDF report of the analysis."""
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas
    from io import BytesIO
    
    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    
    # Add title
    c.setFont("Helvetica-Bold", 16)
    c.drawString(72, 750, "Body Composition Analysis Report")
    
    # Add date and time
    from datetime import datetime
    c.setFont("Helvetica", 10)
    c.drawString(72, 730, f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Add summary section
    c.setFont("Helvetica-Bold", 12)
    c.drawString(72, 700, "Summary")
    c.setFont("Helvetica", 10)
    
    summary = create_summary_report(
        results['region_metrics'],
        results['confidence'],
        results['pose_similarity']
    )
    
    # Simple text wrapping for the summary
    text = c.beginText(72, 680)
    text.setFont("Helvetica", 10)
    for line in summary.split('\n'):
        text.textLine(line.strip())
    c.drawText(text)
    
    # Save the PDF
    c.showPage()
    c.save()
    
    buffer.seek(0)
    return buffer

if __name__ == "__main__":
    main()
