import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import cm
import cv2
from matplotlib.colors import LinearSegmentedColormap

def create_comparison_visualization(before, after, contours, heatmap, alpha=0.5):
    """
    Create a side-by-side comparison visualization with contours and heatmap overlay.
    
    Args:
        before: The before image (RGB)
        after: The after image (RGB)
        contours: The contour overlay image
        heatmap: The difference heatmap
        alpha: Transparency for heatmap overlay
        
    Returns:
        matplotlib figure object
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Before image
    axes[0, 0].imshow(before)
    axes[0, 0].set_title('Before', fontsize=12)
    axes[0, 0].axis('off')
    
    # After image
    axes[0, 1].imshow(after)
    axes[0, 1].set_title('After', fontsize=12)
    axes[0, 1].axis('off')
    
    # Contour overlay
    axes[1, 0].imshow(contours)
    axes[1, 0].set_title('Contour Comparison (Before: White, After: Green)', fontsize=12)
    axes[1, 0].axis('off')
    
    # Heatmap overlay
    axes[1, 1].imshow(after)
    axes[1, 1].imshow(heatmap, alpha=alpha)
    axes[1, 1].set_title('Difference Heatmap (Red: Increase, Blue: Decrease)', fontsize=12)
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    return fig

def generate_metrics_table(region_metrics):
    """
    Generate a styled table of region metrics.
    
    Args:
        region_metrics: Dictionary of region metrics
        
    Returns:
        Pandas DataFrame with styled metrics
    """
    import pandas as pd
    
    # Convert metrics to DataFrame
    df = pd.DataFrame.from_dict(region_metrics, orient='index')
    df = df.reset_index().rename(columns={'index': 'Region'})
    
    # Format values
    df['Delta %'] = df['delta'].apply(lambda x: f"{x:+.1f}%")
    df['Confidence'] = df['confidence'].apply(lambda x: f"{x*100:.0f}%")
    
    # Add color coding based on delta
    def color_delta(val):
        try:
            val = float(val.strip('%'))
            if val > 0.5:
                return 'color: green'
            elif val < -0.5:
                return 'color: red'
            return 'color: black'
        except:
            return ''
    
    # Style the table
    styled_df = df[['Region', 'Delta %', 'Confidence']].style\
        .apply(lambda x: ['background: #f8f9fa' if i%2==0 else 'background: white' for i in range(len(x))], axis=0)
    
    return styled_df

def create_summary_report(region_metrics, confidence, pose_similarity):
    """
    Generate a text summary of the analysis.
    
    Args:
        region_metrics: Dictionary of region metrics
        confidence: Overall confidence score (0-1)
        pose_similarity: Pose similarity score (0-1)
        
    Returns:
        Formatted text summary
    """
    # Calculate overall trend
    positive_deltas = [m['delta'] for m in region_metrics.values() if m['delta'] > 0]
    negative_deltas = [m['delta'] for m in region_metrics.values() if m['delta'] < 0]
    
    if len(positive_deltas) > len(negative_deltas):
        overall_trend = "increase"
    elif len(negative_deltas) > len(positive_deltas):
        overall_trend = "decrease"
    else:
        overall_trend = "mixed changes"
    
    # Get confidence level
    if confidence > 0.8:
        confidence_level = "high"
    elif confidence > 0.6:
        confidence_level = "moderate"
    else:
        confidence_level = "low"
    
    # Generate summary text
    summary = f"""## Analysis Summary
    
**Overall Trend:** Visual analysis indicates a *{overall_trend}* in body measurements with *{confidence_level}* confidence.

**Key Observations:**
"""
    
    # Add region-specific observations
    for region, metrics in region_metrics.items():
        delta = metrics['delta']
        conf = metrics['confidence']
        
        if delta > 0.5:
            change = f"increase of {abs(delta):.1f}%"
        elif delta < -0.5:
            change = f"decrease of {abs(delta):.1f}%"
        else:
            change = "minimal change"
            
        summary += f"- **{region.capitalize()}:** {change} (confidence: {conf*100:.0f}%)\n"
    
    # Add pose similarity note
    if pose_similarity < 0.7:
        summary += "\n**Note:** The poses in the two images differ significantly, which may affect the accuracy of the comparison. "
        summary += "For best results, use images with similar poses and lighting conditions.\n"
    
    # Add disclaimer
    summary += """
**Disclaimer:** This analysis is based on visual estimation only and should not be considered medical advice. 
Results may be affected by factors such as lighting, clothing, pose, and camera angle. 
Consult with a healthcare professional for accurate body composition assessment.
"""
    return summary

def apply_color_map(image, colormap='viridis'):
    """Apply a colormap to a grayscale image."""
    # Normalize to 0-1
    if image.dtype == np.uint8:
        image = image.astype(float) / 255.0
    
    # Apply colormap
    cmap = cm.get_cmap(colormap)
    colored = cmap(image)
    
    # Convert to 8-bit RGB
    return (colored[..., :3] * 255).astype(np.uint8)

def create_contour_overlay(image, mask, color=(0, 255, 0), thickness=2):
    """Create an image with contours overlaid."""
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Draw contours
    overlay = image.copy()
    cv2.drawContours(overlay, contours, -1, color, thickness)
    
    return overlay
