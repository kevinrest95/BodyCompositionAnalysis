import numpy as np
from scipy import ndimage
from scipy.spatial import distance
from scipy.stats import bootstrap
import cv2

def calculate_region_metrics(before_img, after_img, before_mask, after_mask, landmarks1, landmarks2):
    """
    Calculate metrics for different body regions between two images.
    
    Args:
        before_img: The before image (RGB)
        after_img: The after image (RGB)
        before_mask: Binary mask for the before image
        after_mask: Binary mask for the after image
        landmarks1: MediaPipe landmarks for the before image
        landmarks2: MediaPipe landmarks for the after image
        
    Returns:
        Dictionary containing region metrics and confidence scores
    """
    # Define body regions based on MediaPipe landmarks
    regions = {
        'shoulders': [11, 12],  # Left and right shoulders
        'chest': [11, 12, 23, 24],  # Shoulders and hips
        'abdomen': [23, 24],  # Hips
        'upper_arms': [11, 12, 13, 14],  # Shoulders and elbows
        'thighs': [23, 24, 25, 26],  # Hips and knees
    }
    
    # Convert landmarks to numpy arrays
    points1 = np.array([(lm.x * before_img.shape[1], lm.y * before_img.shape[0]) 
                       for lm in landmarks1])
    points2 = np.array([(lm.x * after_img.shape[1], lm.y * after_img.shape[0])
                       for lm in landmarks2])
    
    # Calculate scale factor based on shoulder width
    shoulder_width1 = distance.euclidean(points1[11], points1[12])
    shoulder_width2 = distance.euclidean(points2[11], points2[12])
    scale_factor = shoulder_width2 / shoulder_width1
    
    # Initialize results
    results = {}
    
    for region_name, landmark_indices in regions.items():
        # Get region masks
        region_mask1 = np.zeros_like(before_mask)
        region_mask2 = np.zeros_like(after_mask)
        
        # Create convex hull for the region
        hull1 = cv2.convexHull(points1[landmark_indices].astype(np.int32))
        hull2 = cv2.convexHull(points2[landmark_indices].astype(np.int32))
        
        # Fill the convex hull to create a mask
        cv2.fillPoly(region_mask1, [hull1], 255)
        cv2.fillPoly(region_mask2, [hull2], 255)
        
        # Combine with body mask
        region_mask1 = cv2.bitwise_and(region_mask1, before_mask)
        region_mask2 = cv2.bitwise_and(region_mask2, after_mask)
        
        # Calculate region area
        area1 = np.sum(region_mask1 > 0)
        area2 = np.sum(region_mask2 > 0)
        
        # Calculate normalized area (accounting for scale difference)
        normalized_area2 = area2 / (scale_factor ** 2)
        
        # Calculate percentage change
        if area1 > 0:
            delta_pct = ((normalized_area2 - area1) / area1) * 100
        else:
            delta_pct = 0.0
        
        # Calculate confidence based on region size and scale factor
        confidence = min(area1, normalized_area2) / max(area1, normalized_area2, 1)
        
        # Store results
        results[region_name] = {
            'area_before': area1,
            'area_after': area2,
            'normalized_area_after': normalized_area2,
            'delta_pct': delta_pct,
            'confidence': confidence
        }
    
    return results

def calculate_pose_similarity(landmarks1, landmarks2):
    """
    Calculate similarity between two sets of pose landmarks.
    
    Args:
        landmarks1: First set of landmarks
        landmarks2: Second set of landmarks
        
    Returns:
        Similarity score (0-1)
    """
    # Convert landmarks to numpy arrays
    points1 = np.array([(lm.x, lm.y) for lm in landmarks1])
    points2 = np.array([(lm.x, lm.y) for lm in landmarks2])
    
    # Calculate Procrustes distance (measure of shape difference)
    # Center both sets of points
    points1_centered = points1 - np.mean(points1, axis=0)
    points2_centered = points2 - np.mean(points2, axis=0)
    
    # Scale to unit norm
    norm1 = np.linalg.norm(points1_centered)
    norm2 = np.linalg.norm(points2_centered)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    points1_centered /= norm1
    points2_centered /= norm2
    
    # Calculate Procrustes distance
    procrustes_dist = np.linalg.norm(points1_centered - points2_centered)
    
    # Convert to similarity score (0-1)
    similarity = 1.0 / (1.0 + procrustes_dist)
    
    return similarity

def bootstrap_confidence_intervals(metric_func, data, n_resamples=1000):
    """
    Calculate bootstrap confidence intervals for a metric.
    
    Args:
        metric_func: Function that calculates the metric of interest
        data: Input data for the metric function
        n_resamples: Number of bootstrap resamples
        
    Returns:
        Dictionary with mean and confidence interval
    """
    # Convert data to numpy array if it isn't already
    data = np.asarray(data)
    
    # Perform bootstrap resampling
    bootstrap_result = bootstrap(
        (data,),
        metric_func,
        n_resamples=n_resamples,
        confidence_level=0.95,
        method='percentile'
    )
    
    return {
        'mean': np.mean(data),
        'ci_lower': bootstrap_result.confidence_interval.low,
        'ci_upper': bootstrap_result.confidence_interval.high,
        'std': np.std(data)
    }

def calculate_texture_features(image, mask):
    """
    Calculate texture features from an image region.
    
    Args:
        image: Input image (grayscale)
        mask: Binary mask defining the region of interest
        
    Returns:
        Dictionary of texture features
    """
    if len(image.shape) > 2:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply mask
    masked = cv2.bitwise_and(image, image, mask=mask.astype(np.uint8))
    
    # Calculate basic statistics
    pixels = masked[mask > 0]
    if len(pixels) == 0:
        return {}
    
    features = {
        'mean_intensity': float(np.mean(pixels)),
        'std_intensity': float(np.std(pixels)),
        'skewness': float(np.mean((pixels - np.mean(pixels))**3) / (np.std(pixels)**3 + 1e-6)),
        'kurtosis': float(np.mean((pixels - np.mean(pixels))**4) / (np.var(pixels)**2 + 1e-6) - 3)
    }
    
    return features
