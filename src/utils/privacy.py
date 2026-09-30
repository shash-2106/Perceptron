import cv2

def blur_sensitive_regions(image, bboxes, ksize=(51, 51)):
    """
    A lightweight OpenCV helper function to blur license plates and faces
    before saving figures for reports or dashboards.
    
    Args:
        image: OpenCV image (numpy array)
        bboxes: List of bounding boxes [x_min, y_min, x_max, y_max] to blur
        ksize: Kernel size for Gaussian blur
    Returns:
        image with blurred regions
    """
    img_copy = image.copy()
    for bbox in bboxes:
        x_min, y_min, x_max, y_max = [int(v) for v in bbox]
        # Ensure coordinates are within image boundaries
        x_min = max(0, x_min)
        y_min = max(0, y_min)
        x_max = min(image.shape[1], x_max)
        y_max = min(image.shape[0], y_max)
        
        region = img_copy[y_min:y_max, x_min:x_max]
        if region.size > 0:
            blurred_region = cv2.GaussianBlur(region, ksize, 0)
            img_copy[y_min:y_max, x_min:x_max] = blurred_region
            
    return img_copy
