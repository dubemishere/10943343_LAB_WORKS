import cv2
import matplotlib.pyplot as plt
import os

def load_and_process_image():
    """
    Load an image, convert to grayscale, display both images, and save the grayscale version.
    """
    # Get the current script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Define the image path
    image_path = os.path.join(script_dir, '7A461250-126D-4B9D-BC65-6442E8C57E6A.jpeg')
    
    # Check if the image file exists
    if not os.path.exists(image_path):
        print(f"Error: Image file not found at {image_path}")
        return
    
    # Load the original image
    original_image = cv2.imread(image_path)
    
    if original_image is None:
        print(f"Error: Could not load image from {image_path}")
        return
    
    # Convert BGR to RGB for proper display with matplotlib
    original_image_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
    
    # Convert the image to grayscale
    grayscale_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
    
    # Display both images
    plt.figure(figsize=(12, 6))
    
    # Display original image
    plt.subplot(1, 2, 1)
    plt.imshow(original_image_rgb)
    plt.title('Original Image')
    plt.axis('off')
    
    # Display grayscale image
    plt.subplot(1, 2, 2)
    plt.imshow(grayscale_image, cmap='gray')
    plt.title('Grayscale Image')
    plt.axis('off')
    
    # Show the plot
    plt.tight_layout()
    plt.show()
    
    # Save the grayscale image as photo_gray.jpg
    output_path = os.path.join(script_dir, 'photo_gray.jpg')
    cv2.imwrite(output_path, grayscale_image)
    
    print(f"Original image loaded from: {image_path}")
    print(f"Grayscale image saved as: {output_path}")
    print(f"Original image shape: {original_image.shape}")
    print(f"Grayscale image shape: {grayscale_image.shape}")

if __name__ == "__main__":
    load_and_process_image()
