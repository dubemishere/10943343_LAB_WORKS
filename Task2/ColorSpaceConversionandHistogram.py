import cv2
import matplotlib.pyplot as plt
import numpy as np
import os

def main():
    """
    Main function that performs all required tasks:
    - Loads a color image
    - Converts to Grayscale, HSV, and LAB color spaces
    - Displays each converted image
    - Saves each converted image with appropriate filenames
    - Plots and displays histogram of the grayscale image
    """
    # Get the current script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Define the image path
    image_path = os.path.join(script_dir, '7A461250-126D-4B9D-BC65-6442E8C57E6A.jpeg')
    
    # Check if the image file exists
    if not os.path.exists(image_path):
        print(f"Error: Image file not found at {image_path}")
        return
    
    # Load the original color image
    original_image = cv2.imread(image_path)
    
    if original_image is None:
        print(f"Error: Could not load image from {image_path}")
        return
    
    print(f"Original image loaded: {image_path}")
    print(f"Image dimensions: {original_image.shape}")
    
    # Convert BGR to RGB for proper display with matplotlib
    original_image_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
    
    # === COLOR SPACE CONVERSIONS ===
    
    # 1. Convert to Grayscale
    grayscale_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
    
    # 2. Convert to HSV
    hsv_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2HSV)
    
    # 3. Convert to LAB
    lab_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2LAB)
    
    # === DISPLAY ALL CONVERTED IMAGES ===
    
    # Create a figure with subplots to display all images
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Color Space Conversions', fontsize=16, fontweight='bold')
    
    # Display original image
    axes[0, 0].imshow(original_image_rgb)
    axes[0, 0].set_title('Original Image (RGB)', fontsize=12)
    axes[0, 0].axis('off')
    
    # Display grayscale image
    axes[0, 1].imshow(grayscale_image, cmap='gray')
    axes[0, 1].set_title('Grayscale', fontsize=12)
    axes[0, 1].axis('off')
    
    # Display HSV image
    axes[1, 0].imshow(hsv_image)
    axes[1, 0].set_title('HSV Color Space', fontsize=12)
    axes[1, 0].axis('off')
    
    # Display LAB image
    axes[1, 1].imshow(lab_image)
    axes[1, 1].set_title('LAB Color Space', fontsize=12)
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # === SAVE CONVERTED IMAGES ===
    
    # Save grayscale image
    grayscale_path = os.path.join(script_dir, 'photo_grayscale.jpg')
    cv2.imwrite(grayscale_path, grayscale_image)
    print(f"✓ Grayscale image saved: photo_grayscale.jpg")
    
    # Save HSV image
    hsv_path = os.path.join(script_dir, 'photo_hsv.jpg')
    cv2.imwrite(hsv_path, hsv_image)
    print(f"✓ HSV image saved: photo_hsv.jpg")
    
    # Save LAB image
    lab_path = os.path.join(script_dir, 'photo_lab.jpg')
    cv2.imwrite(lab_path, lab_image)
    print(f"✓ LAB image saved: photo_lab.jpg")
    
    # === HISTOGRAM OF GRAYSCALE IMAGE ===
    
    # Calculate histogram for grayscale image
    hist = cv2.calcHist([grayscale_image], [0], None, [256], [0, 256])
    
    # Create and display histogram plot
    plt.figure(figsize=(10, 6))
    plt.plot(hist, color='black', linewidth=2)
    plt.title('Histogram of Grayscale Image', fontsize=14, fontweight='bold')
    plt.xlabel('Pixel Intensity Value (0-255)', fontsize=12)
    plt.ylabel('Number of Pixels', fontsize=12)
    plt.xlim([0, 256])
    plt.grid(True, alpha=0.3)
    
    # Add statistical information
    mean_intensity = np.mean(grayscale_image)
    plt.axvline(mean_intensity, color='red', linestyle='--', linewidth=2, 
                label=f'Mean: {mean_intensity:.1f}')
    
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    # Print summary statistics
    print(f"\n=== SUMMARY ===")
    print(f"✓ Original image processed: {original_image.shape[1]}x{original_image.shape[0]} pixels")
    print(f"✓ Color space conversions completed: Grayscale, HSV, LAB")
    print(f"✓ All images displayed successfully")
    print(f"✓ All converted images saved")
    print(f"✓ Grayscale histogram displayed")
    print(f"✓ Grayscale image statistics - Mean: {mean_intensity:.2f}, Std: {np.std(grayscale_image):.2f}")

if __name__ == "__main__":
    print("=== COLOR SPACE CONVERSION AND HISTOGRAM ANALYSIS ===")
    main()
    print("Processing completed successfully!")
