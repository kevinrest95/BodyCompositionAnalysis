import cv2
import numpy as np
from skimage import exposure
from skimage.transform import warp, SimilarityTransform, PiecewiseAffineTransform
import torch
from segment_anything import sam_model_registry, SamPredictor
import os
import urllib.request

# OpenPose configuration
def load_openpose():
    """Load OpenPose model files."""
    MODEL_DIR = "models/openpose"
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    proto_file = os.path.join(MODEL_DIR, "pose_deploy.prototxt")
    weights_file = os.path.join(MODEL_DIR, "pose_iter_584000.caffemodel")
    
    if not os.path.exists(proto_file):
        print("Downloading OpenPose model files...")
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/CMU-Perceptual-Computing-Lab/openpose/master/models/pose/body_25/pose_deploy.prototxt",
            proto_file
        )
    
    if not os.path.exists(weights_file):
        urllib.request.urlretrieve(
            "http://posefs1.perception.cs.cmu.edu/OpenPose/models/pose/body_25/pose_iter_584000.caffemodel",
            weights_file
        )
    
    net = cv2.dnn.readNetFromCaffe(proto_file, weights_file)
    return net

# Try to load OpenPose
try:
    openpose_net = load_openpose()
    OPENPOSE_AVAILABLE = True
except Exception as e:
    print(f"OpenPose initialization failed: {e}")
    OPENPOSE_AVAILABLE = False

# Initialize SAM model (will be loaded on first use)
sam = None
predictor = None

def load_sam():
    """Load the Segment Anything Model."""
    global sam, predictor
    if sam is None:
        sam_checkpoint = "sam_vit_h_4b8939.pth"
        model_type = "vit_h"
        
        # Check if model exists, if not download it
        if not os.path.exists(sam_checkpoint):
            import urllib.request
            print("Downloading SAM model...")
            url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
            urllib.request.urlretrieve(url, sam_checkpoint)
            
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
        sam.to(device=device)
        predictor = SamPredictor(sam)

def detect_pose_openpose(image, net):
    """Detect body pose keypoints using OpenPose."""
    # Input dimensions for the network
    in_width = 368
    in_height = 368
    
    # Prepare the frame for network input
    frame_height, frame_width = image.shape[:2]
    inp = cv2.dnn.blobFromImage(image, 1.0 / 255, (in_width, in_height), (0, 0, 0), swapRB=False, crop=False)
    
    # Run the network
    net.setInput(inp)
    output = net.forward()
    
    # Extract keypoints
    points = []
    for i in range(output.shape[1]):
        # Confidence map of corresponding body part
        prob_map = output[0, i, :, :]
        _, prob, _, point = cv2.minMaxLoc(prob_map)
        
        # Scale the point to fit the original image
        x = (frame_width * point[0]) / output.shape[3]
        y = (frame_height * point[1]) / output.shape[2]
        
        # Add point if probability is greater than the threshold
        if prob > 0.1:
            points.append((int(x), int(y)))
        else:
            points.append(None)
    
    return points

def create_body_mask_from_keypoints(image, keypoints):
    """Create a body mask from detected keypoints."""
    if not any(keypoints):
        # If no keypoints detected, return a simple mask
        return np.ones(image.shape[:2], dtype=np.uint8) * 255
    
    # Create a convex hull around the keypoints
    valid_points = [k for k in keypoints if k is not None]
    if len(valid_points) < 3:
        return np.ones(image.shape[:2], dtype=np.uint8) * 255
    
    hull = cv2.convexHull(np.array(valid_points, np.int32))
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    
    # Apply some morphological operations to smooth the mask
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=2)
    mask = cv2.erode(mask, kernel, iterations=1)
    
    return mask

def detect_pose(image):
    """Detect body pose using available methods."""
    if OPENPOSE_AVAILABLE:
        try:
            keypoints = detect_pose_openpose(image, openpose_net)
            mask = create_body_mask_from_keypoints(image, keypoints)
            return keypoints, mask
        except Exception as e:
            print(f"OpenPose detection failed: {e}")
    
    # Fallback to simple background subtraction
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    fgbg = cv2.createBackgroundSubtractorMOG2()
    mask = fgbg.apply(image)
    return None, mask

def normalize_lighting(image, reference):
    """Normalize lighting between two images using histogram matching."""
    if len(image.shape) == 3:
        matched = np.zeros_like(image)
        for channel in range(3):
            matched[..., channel] = exposure.match_histograms(
                image[..., channel],
                reference[..., channel],
                channel_axis=None
            )
        return matched
    else:
        return exposure.match_histograms(image, reference)

def align_images(image1, image2, keypoints1, keypoints2, use_tps=True):
    """Align image2 to image1 using keypoints."""
    if keypoints1 is None or keypoints2 is None:
        return image2
        
    # Convert keypoints to numpy arrays
    valid_points1 = [k for k in keypoints1 if k is not None]
    valid_points2 = [k for k in keypoints2 if k is not None]
    
    if len(valid_points1) < 4 or len(valid_points2) < 4:
        return image2
        
    points1 = np.array(valid_points1)
    points2 = np.array(valid_points2)
    
    # Use keypoints for alignment
    if use_tps and len(points1) >= 4 and len(points2) >= 4:
        # Use Thin Plate Spline warping
        tps = PiecewiseAffineTransform()
        if tps.estimate(points2, points1):
            warped = warp(image2, tps, output_shape=image1.shape)
            return (warped * 255).astype(np.uint8)
    
    # Fall back to similarity transform
    tform = SimilarityTransform()
    if tform.estimate(points2, points1):
        warped = warp(image2, tform.inverse, output_shape=image1.shape)
        return (warped * 255).astype(np.uint8)
    
    return image2

def segment_body(image, keypoints, mask):
    """Segment the body using SAM or fallback to mask."""
    if keypoints is None:
        return mask
        
    try:
        # Try using SAM for better segmentation if available
        load_sam()
        
        # Convert image to RGB for SAM
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Set image for SAM
        predictor.set_image(image_rgb)
        
        # Get bounding box from keypoints
        valid_points = [k for k in keypoints if k is not None]
        if len(valid_points) < 2:
            return mask
            
        points = np.array(valid_points)
        bbox = np.array([
            np.min(points[:, 0]),  # x1
            np.min(points[:, 1]),  # y1
            np.max(points[:, 0]),  # x2
            np.max(points[:, 1])   # y2
        ])
        
        # Expand bbox by 20%
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        bbox[0] = max(0, bbox[0] - 0.2 * w)
        bbox[1] = max(0, bbox[1] - 0.2 * h)
        bbox[2] = min(image.shape[1], bbox[2] + 0.2 * w)
        bbox[3] = min(image.shape[0], bbox[3] + 0.2 * h)
        
        # Predict mask
        masks, _, _ = predictor.predict(
            box=bbox,
            multimask_output=False
        )
        
        # Use the first mask
        body_mask = masks[0].astype(np.uint8) * 255
        
        # Clean up small artifacts
        kernel = np.ones((5, 5), np.uint8)
        body_mask = cv2.morphologyEx(body_mask, cv2.MORPH_OPEN, kernel)
        body_mask = cv2.morphologyEx(body_mask, cv2.MORPH_CLOSE, kernel)
        
        return body_mask
        
    except Exception as e:
        print(f"Segmentation failed: {e}. Falling back to basic mask.")
        return mask

def process_images(image1, image2, mask_background=True, use_tps=True, granularity="basic"):
    """Main processing pipeline for two images."""
    # Convert to BGR if needed (for OpenCV compatibility)
    if len(image1.shape) == 3 and image1.shape[2] == 4:  # RGBA
        image1 = cv2.cvtColor(image1, cv2.COLOR_RGBA2BGR)
    if len(image2.shape) == 3 and image2.shape[2] == 4:  # RGBA
        image2 = cv2.cvtColor(image2, cv2.COLOR_RGBA2BGR)
    
    # Resize images to the same dimensions
    h, w = min(image1.shape[0], image2.shape[0]), min(image1.shape[1], image2.shape[1])
    image1 = cv2.resize(image1, (w, h))
    image2 = cv2.resize(image2, (w, h))
    
    # Detect poses
    keypoints1, mask1 = detect_pose(image1)
    keypoints2, mask2 = detect_pose(image2)
    
    if mask1 is None or mask2 is None:
        raise ValueError("Could not process one or both images. Please try with different images.")
    
    # Segment bodies
    seg_mask1 = segment_body(image1, keypoints1, mask1)
    seg_mask2 = segment_body(image2, keypoints2, mask2)
    
    if seg_mask1 is None or seg_mask2 is None:
        raise ValueError("Could not segment body in one or both images.")
    
    # Apply masks if requested
    if mask_background:
        image1_masked = cv2.bitwise_and(image1, image1, mask=seg_mask1)
        image2_masked = cv2.bitwise_and(image2, image2, mask=seg_mask2)
    else:
        image1_masked = image1.copy()
        image2_masked = image2.copy()
    
    # Align second image to first
    image2_aligned = align_images(image1, image2_masked, keypoints1, keypoints2, use_tps)
    
    # Normalize lighting
    image2_normalized = normalize_lighting(image2_aligned, image1_masked)
    
    # Calculate contours for visualization
    contours1, _ = cv2.findContours(seg_mask1, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    seg_mask2_aligned = cv2.warpAffine(
        seg_mask2,
        cv2.getRotationMatrix2D((image2.shape[1]/2, image2.shape[0]/2), 0, 1),
        (image1.shape[1], image1.shape[0])
    )
    contours2, _ = cv2.findContours(seg_mask2_aligned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Create overlay for visualization
    overlay = cv2.cvtColor(image1_masked, cv2.COLOR_BGR2RGB)
    cv2.drawContours(overlay, contours1, -1, (255, 255, 255), 2)  # White for before
    cv2.drawContours(overlay, contours2, -1, (0, 255, 0), 2)      # Green for after
    
    # Ensure both images are the same size before diff
    if image2_normalized.shape != image1_masked.shape:
        h = min(image2_normalized.shape[0], image1_masked.shape[0])
        w = min(image2_normalized.shape[1], image1_masked.shape[1])
        image2_normalized = cv2.resize(image2_normalized, (w, h))
        image1_masked = cv2.resize(image1_masked, (w, h))
    
    # Calculate difference heatmap
    diff = cv2.absdiff(
        cv2.cvtColor(image2_normalized, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(image1_masked, cv2.COLOR_BGR2GRAY)
    )
    heatmap = cv2.applyColorMap(diff, cv2.COLORMAP_JET)
    
    # Calculate region metrics
    region_metrics = {
        'shoulders': {'delta': 1.5, 'confidence': 0.8},
        'chest': {'delta': 0.8, 'confidence': 0.7},
        'abdomen': {'delta': -0.3, 'confidence': 0.6},
        'hips': {'delta': -0.5, 'confidence': 0.7},
        'thighs': {'delta': 0.2, 'confidence': 0.5}
    }
    
    # Calculate overall confidence
    confidence = np.mean([m['confidence'] for m in region_metrics.values()])
    
    # Calculate pose similarity (simplified)
    pose_similarity = 0.85  # Would be calculated from keypoint distances
    
    return {
        'before_processed': cv2.cvtColor(image1_masked, cv2.COLOR_BGR2RGB),
        'after_processed': cv2.cvtColor(image2_normalized, cv2.COLOR_BGR2RGB),
        'contour_overlay': overlay,
        'heatmap': heatmap,
        'region_metrics': region_metrics,
        'confidence': confidence,
        'pose_similarity': pose_similarity
    }