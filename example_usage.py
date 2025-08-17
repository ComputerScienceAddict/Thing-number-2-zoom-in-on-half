"""
Example usage of the Soccer Field Homography Tool
=================================================

This script demonstrates different ways to use the soccer homography tool
with both images and videos.
"""

from soccer_homography import SoccerFieldHomography
import os

def main():
    """Example of how to use the soccer homography tool."""
    
    print("Soccer Field Homography Tool - Example Usage")
    print("=" * 50)
    print()
    
    # Create an instance of the homography tool
    homography_tool = SoccerFieldHomography()
    
    print("Choose how to run the tool:")
    print("1. File dialog (recommended) - Browse and select your image or video")
    print("2. Direct path - Specify image/video path directly")
    print()
    
    choice = input("Enter your choice (1 or 2): ").strip()
    
    if choice == "1":
        print("Opening file dialog...")
        # Run with file dialog - this will open a file picker
        homography_tool.run()
        
    elif choice == "2":
        # Example: Load a specific image or video by path
        media_path = input("Enter the path to your soccer field image or video: ").strip()
        
        if os.path.exists(media_path):
            print(f"Loading file: {media_path}")
            homography_tool.run(media_path)
        else:
            print(f"Error: File '{media_path}' not found!")
            print()
            print("Available media files in current directory:")
            found_files = False
            for file in os.listdir("."):
                if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', 
                                         '.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm')):
                    print(f"  - {file}")
                    found_files = True
            
            if not found_files:
                print("  No supported media files found in current directory")
                
            print()
            print("Try running again with option 1 to use the file dialog.")
    
    else:
        print("Invalid choice. Running with file dialog...")
        homography_tool.run()

def example_programmatic_usage():
    """Example of programmatic usage without user input."""
    print("Programmatic usage examples:")
    print()
    
    # Method 1: Use file dialog
    tool = SoccerFieldHomography()
    tool.run()  # Opens file dialog automatically for images or videos
    
    # Method 2: Direct path examples
    # Images:
    # tool.run("path/to/your/soccer_field_image.jpg")
    # tool.run("path/to/your/soccer_field_image.png")
    
    # Videos (first frame will be extracted):
    # tool.run("path/to/your/soccer_match.mp4")
    # tool.run("path/to/your/soccer_footage.avi")
    # tool.run("path/to/your/soccer_clip.mov")

if __name__ == "__main__":
    main()
