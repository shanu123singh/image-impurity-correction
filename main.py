import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import gamma
from skimage import measure
import matplotlib.pyplot as plt



# Load the image (adjust the path)
image = cv2.imread(r'C:\Users\singh\OneDrive\Desktop\WhatsApp Image 2024-12-16 at 14.23.30_bb5db318 (Small).jpg')
# Check if the image can be loaded successfully
if image is None:
    print("Error: Could not load image. Check the file path and integrity.")
else:
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # --- Step 1: Detect Impurities --- #

    # 1.1 Thresholding to detect high-intensity impurities
    # Assuming impurities are bright, we can use simple thresholding to find them.
    _, thresholded_image = cv2.threshold(gray_image, 200, 300, cv2.THRESH_BINARY)

    # 1.2 Find Contours (could help detect impurities based on shapes)
    contours, _ = cv2.findContours(thresholded_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # --- Step 2: Solve or Remove Detected Impurities --- #

    # 2.1 Apply Gaussian Blur (to reduce noise)
    blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)

    # 2.2 Median Filter to remove salt-and-pepper noise
    median_filtered_image = cv2.medianBlur(gray_image, 5)

    # 2.3 Apply morphological operations to remove small impurities (e.g., small objects)
    kernel = np.ones((5, 5), np.uint8)
    opened_image = cv2.morphologyEx(gray_image, cv2.MORPH_OPEN, kernel)

    # 2.4 Inpainting: Fill detected contours with nearby pixels (good for large artifacts)
    # Create a mask where impurities are detected
    mask = np.zeros_like(gray_image)
    cv2.drawContours(mask, contours, -1, (255), thickness=cv2.FILLED)

    # Inpainting the detected impurity region
    inpainted_image = cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA)

    # --- Step 3: Display the Results --- #

    plt.figure(figsize=(12, 8))

    # Display the original image
    plt.subplot(2, 3, 1)
    plt.title("Original Image")
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.axis('off')

    # Display the thresholded image (showing detected impurities)
    plt.subplot(2, 3, 2)
    plt.title("Detected Impurities (Thresholding)")
    plt.imshow(thresholded_image, cmap='gray')
    plt.axis('off')

    # Display the blurred image (Gaussian Blur)
    plt.subplot(2, 3, 3)
    plt.title("Blurred Image (Gaussian)")
    plt.imshow(blurred_image, cmap='gray')
    plt.axis('off')

    # Display the median filtered image
    plt.subplot(2, 3, 4)
    plt.title("Median Filtered Image")
    plt.imshow(median_filtered_image, cmap='gray')
    plt.axis('off')

    # Display the morphological opened image (cleaning small impurities)
    plt.subplot(2, 3, 5)
    plt.title("Morphological Operation (Opening)")
    plt.imshow(opened_image, cmap='gray')
    plt.axis('off')

    # Display the inpainted image (after solving impurities)
    plt.subplot(2, 3, 6)
    plt.title("Inpainted Image (Impurities Removed)")
    plt.imshow(cv2.cvtColor(inpainted_image, cv2.COLOR_BGR2RGB))
    plt.axis('off')

    plt.tight_layout()
    plt.ioff()  # Turn off interactive mode
    plt.show()
