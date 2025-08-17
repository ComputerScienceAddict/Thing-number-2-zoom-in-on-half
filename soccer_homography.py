"""
Soccer Field Homography Program
===============================

This program allows you to select keypoints on a soccer field image or video
and applies homography transformation to correct perspective distortion.

Supports both images and videos:
- Images: JPG, JPEG, PNG, BMP, TIFF
- Videos: MP4, AVI, MOV, MKV, WMV, FLV, WEBM (first frame extracted)

Usage:
1. Run the program with: python soccer_homography.py
2. Select an image or video file of a soccer field
3. For videos: First frame is automatically extracted
4. Click on 4 corner points of the field in order: 
   - Top-left corner
   - Top-right corner  
   - Bottom-right corner
   - Bottom-left corner
5. Press 'h' to apply homography transformation
6. Press 'r' to reset points
7. Press 'q' to quit
"""

import cv2
import numpy as np
import os
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import List, Tuple, Optional

class SoccerFieldHomography:
    """
    Main class for soccer field homography transformation.
    Handles point selection, homography calculation, and visualization.
    """
    
    def __init__(self):
        """Initialize the homography tool with default values."""
        # Store the original full-resolution image and display version
        self.original_image: Optional[np.ndarray] = None  # Full resolution
        self.display_image: Optional[np.ndarray] = None   # Resized for display
        
        # List to store selected points for zoom region
        self.selected_points: List[Tuple[int, int]] = []   # Points to define zoom area
        
        # Video processing variables
        self.video_capture: Optional[cv2.VideoCapture] = None
        self.is_video = False
        self.is_playing = False
        self.zoom_region_defined = False
        self.crop_bounds = None  # (min_x, min_y, max_x, max_y)
        
        # Colors for visualization (BGR format)
        self.point_color = (0, 255, 255)       # Yellow for zoom region points
        self.line_color = (0, 165, 255)        # Orange for zoom region lines
        self.text_color = (0, 0, 255)          # Red for text
        
        # Point and line drawing parameters
        self.point_radius = 8
        self.line_thickness = 2
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.7
        self.font_thickness = 2
        
        # Window name for display
        self.window_name = "Soccer Zoom Tool - Click Points Around Ball Area"
        
        # Standard soccer field dimensions (in meters) for reference
        # FIFA standard field: 100-110m x 64-75m (using 105m x 68m)
        self.field_width = 105  # meters
        self.field_height = 68  # meters
        
        # Display settings for better visibility
        self.max_display_width = 1200   # Maximum width for display
        self.max_display_height = 800   # Maximum height for display
        self.scale_factor = 1.0         # Current scaling factor
        self.zoom_level = 1.0           # Current zoom level
        self.show_instructions = True   # Whether to show instruction text
        
    def load_image(self, image_path: str) -> bool:
        """
        Load an image from the specified path.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            True if image loaded successfully, False otherwise
        """
        if not os.path.exists(image_path):
            print(f"Error: Image file '{image_path}' not found!")
            return False
            
        # Load the image at full resolution
        full_image = cv2.imread(image_path)
        
        if full_image is None:
            print(f"Error: Could not load image '{image_path}'!")
            return False
            
        # Store the original full-resolution image
        self.original_image = full_image
        
        # Create resized version for display
        self.display_image = self.resize_for_display(full_image.copy())
        
        print(f"Loaded image: {image_path}")
        print(f"Original size: {self.original_image.shape[1]}x{self.original_image.shape[0]}")
        print(f"Display size: {self.display_image.shape[1]}x{self.display_image.shape[0]}")
        if self.scale_factor != 1.0:
            print(f"Image resized by factor: {self.scale_factor:.2f}")
        return True

    def resize_for_display(self, image: np.ndarray) -> np.ndarray:
        """
        Resize image to fit comfortably on screen while maintaining aspect ratio.
        
        Args:
            image: Input image to resize
            
        Returns:
            Resized image that fits display constraints
        """
        height, width = image.shape[:2]
        
        # Calculate base scale factor to fit within max display dimensions
        width_scale = self.max_display_width / width
        height_scale = self.max_display_height / height
        
        # Use the smaller scale factor to ensure both dimensions fit
        base_scale = min(width_scale, height_scale, 1.0)  # Don't scale up initially
        
        # Apply zoom level to the base scale
        self.scale_factor = base_scale * self.zoom_level
        
        # Calculate new dimensions
        new_width = int(width * self.scale_factor)
        new_height = int(height * self.scale_factor)
        
        # Resize using appropriate interpolation
        if self.scale_factor > 1.0:
            # Upscaling - use cubic interpolation
            resized_image = cv2.resize(image, (new_width, new_height), 
                                     interpolation=cv2.INTER_CUBIC)
        else:
            # Downscaling - use area interpolation
            resized_image = cv2.resize(image, (new_width, new_height), 
                                     interpolation=cv2.INTER_AREA)
        
        return resized_image
        
    def mouse_callback(self, event, x: int, y: int, flags, param):
        """
        Handle mouse click events for point selection.
        
        Args:
            event: OpenCV mouse event type
            x, y: Mouse coordinates
            flags: Additional flags
            param: Additional parameters (unused)
        """
        # Only handle left mouse button clicks
        if event == cv2.EVENT_LBUTTONDOWN:
            # Selecting zoom region points (allow up to 8 points for flexibility)
            if len(self.selected_points) < 8:
                self.selected_points.append((x, y))
                print(f"Point {len(self.selected_points)}: ({x}, {y})")
                
                if len(self.selected_points) >= 2:
                    print(f"{len(self.selected_points)} points selected. Press 'z' to zoom into this region.")
                
                self.update_display()
            else:
                print("Maximum points selected. Press 'z' to zoom or 'r' to reset.")
                
    def update_display(self):
        """Update the display image with current points and lines."""
        # Start with a fresh copy of the display-sized image
        self.display_image = self.resize_for_display(self.original_image.copy())
        
        # Draw selected points
        for i, (x, y) in enumerate(self.selected_points):
            cv2.circle(self.display_image, (x, y), self.point_radius, self.point_color, -1)
            
            # Add point number label
            label = str(i + 1)
            label_size = cv2.getTextSize(label, self.font, self.font_scale, self.font_thickness)[0]
            label_x = x - label_size[0] // 2
            label_y = y - self.point_radius - 10
            
            # Draw text background
            cv2.rectangle(self.display_image, 
                         (label_x - 5, label_y - label_size[1] - 5),
                         (label_x + label_size[0] + 5, label_y + 5),
                         (255, 255, 255), -1)
            
            # Draw the text
            cv2.putText(self.display_image, label, (label_x, label_y),
                       self.font, self.font_scale, self.text_color, self.font_thickness)
        
        # Draw lines connecting the points
        if len(self.selected_points) > 1:
            for i in range(len(self.selected_points)):
                start_point = self.selected_points[i]
                end_point = self.selected_points[(i + 1) % len(self.selected_points)]
                cv2.line(self.display_image, start_point, end_point, 
                        self.line_color, self.line_thickness)
        
        # Add instruction text
        self.add_instruction_text()
        
        # Update the window
        cv2.imshow(self.window_name, self.display_image)
        
    def add_instruction_text(self):
        """Add instruction text to the display image."""
        if not self.show_instructions:
            return
            
        if self.is_video and not self.zoom_region_defined:
            instructions = [
                f"Points: {len(self.selected_points)} (need 2+)",
                "Click around ball area",
                "z:start real-time video",
                "r:reset +/-:zoom i:hide q:quit"
            ]
        elif self.is_video and self.zoom_region_defined:
            instructions = [
                "Real-time mode ready",
                "SPACE:play/pause ESC:stop",
                "Ball tracking active",
                "q:quit to main menu"
            ]
        else:
            instructions = [
                f"Points: {len(self.selected_points)} (need 2+)",
                "Click around ball area",
                "z:zoom into region",
                "r:reset +/-:zoom i:hide q:quit"
            ]
        
        # Position text on the right side of the image
        img_height, img_width = self.display_image.shape[:2]
        text_x = img_width - 250  # Position from right edge
        text_y = 30
        line_height = 25
        
        # Make sure text doesn't go off screen
        text_x = max(10, text_x)
        
        for i, instruction in enumerate(instructions):
            y_pos = text_y + i * line_height
            
            # Draw semi-transparent background for better visibility
            text_size = cv2.getTextSize(instruction, self.font, self.font_scale, self.font_thickness)[0]
            
            # Create overlay for semi-transparent background
            overlay = self.display_image.copy()
            cv2.rectangle(overlay,
                         (text_x - 5, y_pos - text_size[1] - 5),
                         (text_x + text_size[0] + 5, y_pos + 5),
                         (0, 0, 0), -1)
            
            # Blend overlay with original image (70% opacity)
            alpha = 0.7
            cv2.addWeighted(overlay, alpha, self.display_image, 1 - alpha, 0, self.display_image)
            
            # Draw the instruction text
            cv2.putText(self.display_image, instruction, (text_x, y_pos),
                       self.font, self.font_scale, (255, 255, 255), self.font_thickness)
    
    def reset_points(self):
        """Reset all selected points."""
        self.selected_points.clear()
        print("Points reset!")
        self.update_display()

    def zoom_in(self):
        """Zoom in the display (make image larger)."""
        self.zoom_level *= 1.2
        self.zoom_level = min(self.zoom_level, 3.0)  # Max 3x zoom
        print(f"Zoom level: {self.zoom_level:.1f}x")
        self.update_display()

    def zoom_out(self):
        """Zoom out the display (make image smaller)."""
        self.zoom_level /= 1.2
        self.zoom_level = max(self.zoom_level, 0.3)  # Min 0.3x zoom
        print(f"Zoom level: {self.zoom_level:.1f}x")
        self.update_display()

    def toggle_instructions(self):
        """Toggle the display of instruction text."""
        self.show_instructions = not self.show_instructions
        if self.show_instructions:
            print("Instructions shown")
        else:
            print("Instructions hidden")
        self.update_display()
        
    def create_field_template(self, output_width: int = 800, output_height: int = 600) -> np.ndarray:
        """
        Create a top-down template of a soccer field.
        
        Args:
            output_width: Width of the output template
            output_height: Height of the output template
            
        Returns:
            Template image of soccer field from top-down view
        """
        # Create a green field background
        field_template = np.zeros((output_height, output_width, 3), dtype=np.uint8)
        field_template[:] = (34, 139, 34)  # Forest green color
        
        # Calculate field dimensions for drawing
        margin = 50
        field_w = output_width - 2 * margin
        field_h = output_height - 2 * margin
        
        # White color for field markings
        white = (255, 255, 255)
        thickness = 3
        
        # Draw field boundary
        cv2.rectangle(field_template, (margin, margin), 
                     (margin + field_w, margin + field_h), white, thickness)
        
        # Draw center line
        center_x = output_width // 2
        cv2.line(field_template, (center_x, margin), 
                (center_x, margin + field_h), white, thickness)
        
        # Draw center circle
        center_y = output_height // 2
        center_radius = min(field_w, field_h) // 8
        cv2.circle(field_template, (center_x, center_y), center_radius, white, thickness)
        
        # Draw penalty areas (simplified)
        penalty_w = field_w // 6
        penalty_h = field_h // 3
        
        # Left penalty area
        cv2.rectangle(field_template, 
                     (margin, center_y - penalty_h // 2),
                     (margin + penalty_w, center_y + penalty_h // 2), white, thickness)
        
        # Right penalty area  
        cv2.rectangle(field_template,
                     (margin + field_w - penalty_w, center_y - penalty_h // 2),
                     (margin + field_w, center_y + penalty_h // 2), white, thickness)
        
        # Draw goals
        goal_w = thickness * 3
        goal_h = field_h // 6
        
        # Left goal
        cv2.rectangle(field_template,
                     (margin - goal_w, center_y - goal_h // 2),
                     (margin, center_y + goal_h // 2), white, -1)
        
        # Right goal
        cv2.rectangle(field_template,
                     (margin + field_w, center_y - goal_h // 2),
                     (margin + field_w + goal_w, center_y + goal_h // 2), white, -1)
        
        return field_template
        


    def define_zoom_region(self):
        """Define the zoom region from selected points for real-time processing."""
        if len(self.selected_points) < 2:
            print("Error: Need at least 2 points to define zoom region!")
            return
            
        print("Defining zoom region for real-time video...")
        
        # Convert selected points and scale back to original coordinates
        points = np.array(self.selected_points, dtype=np.float32)
        
        # Scale points back to original image coordinates if image was resized
        if self.scale_factor != 1.0:
            points = points / self.scale_factor
            print(f"Scaling points back by factor: {1/self.scale_factor:.2f}")
        
        # Find bounding box of all selected points
        min_x = int(np.min(points[:, 0]))
        max_x = int(np.max(points[:, 0]))
        min_y = int(np.min(points[:, 1]))
        max_y = int(np.max(points[:, 1]))
        
        # Add some padding around the selected area
        padding = 50  # pixels
        min_x = max(0, min_x - padding)
        min_y = max(0, min_y - padding)
        
        # Store crop bounds for real-time processing
        self.crop_bounds = (min_x, min_y, max_x, max_y)
        self.zoom_region_defined = True
        
        print(f"Zoom region defined: {max_x-min_x}x{max_y-min_y}")
        
        if self.is_video:
            print("Starting real-time video with zoom region...")
            self.start_video_playback()
        else:
            # For images, show the zoomed region once
            self.show_zoomed_frame(self.original_image)

    def show_zoomed_frame(self, frame):
        """Extract and show zoomed region from a single frame."""
        if not self.zoom_region_defined or self.crop_bounds is None:
            return
            
        min_x, min_y, max_x, max_y = self.crop_bounds
        
        # Ensure bounds are within frame dimensions
        max_x = min(frame.shape[1], max_x)
        max_y = min(frame.shape[0], max_y)
        
        # Crop the region from frame
        cropped_region = frame[min_y:max_y, min_x:max_x]
        
        if cropped_region.size == 0:
            return
        
        # Calculate zoom factor (scale up by 3x for better detail)
        zoom_factor = 3.0
        new_width = int(cropped_region.shape[1] * zoom_factor)
        new_height = int(cropped_region.shape[0] * zoom_factor)
        
        # Scale up the cropped region using high-quality interpolation
        zoomed_image = cv2.resize(cropped_region, (new_width, new_height), 
                                interpolation=cv2.INTER_CUBIC)
        
        # Display the zoomed region
        cv2.imshow("Zoomed Region - Ball Detail View", zoomed_image)
        
        return zoomed_image

    def start_video_playback(self):
        """Start real-time video playback with zoom region."""
        if not self.is_video or self.video_capture is None:
            print("Error: No video loaded!")
            return
            
        print("Starting real-time video playback...")
        print("Press SPACEBAR to play/pause, ESC to stop")
        
        self.is_playing = True
        
        # Reset video to beginning
        self.video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        while True:
            if self.is_playing:
                ret, frame = self.video_capture.read()
                
                if not ret:
                    # End of video, restart from beginning
                    self.video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                
                # Show original video (resized for display)
                display_frame = self.resize_for_display(frame.copy())
                
                # Draw zoom region bounds on original video
                if self.zoom_region_defined and self.crop_bounds:
                    min_x, min_y, max_x, max_y = self.crop_bounds
                    # Scale bounds to display size
                    if self.scale_factor != 1.0:
                        min_x = int(min_x * self.scale_factor)
                        min_y = int(min_y * self.scale_factor)
                        max_x = int(max_x * self.scale_factor)
                        max_y = int(max_y * self.scale_factor)
                    
                    # Draw rectangle around zoom region
                    cv2.rectangle(display_frame, (min_x, min_y), (max_x, max_y), 
                                self.line_color, 3)
                    cv2.putText(display_frame, "ZOOM REGION", (min_x, min_y - 10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.line_color, 2)
                
                cv2.imshow(self.window_name, display_frame)
                
                # Show zoomed region in real-time
                self.show_zoomed_frame(frame)
            
            # Handle keyboard input
            key = cv2.waitKey(30) & 0xFF
            
            if key == 27:  # ESC key - stop video
                break
            elif key == ord(' '):  # SPACEBAR - play/pause
                self.is_playing = not self.is_playing
                print("Video paused" if not self.is_playing else "Video playing")
            elif key == ord('q'):  # Q - quit
                break
                
        print("Video playback stopped.")
        
    def select_media_file(self) -> str:
        """
        Open a file dialog to select an image or video file.
        
        Returns:
            Selected media file path, or None if cancelled
        """
        # Create a root window (hidden)
        root = tk.Tk()
        root.withdraw()  # Hide the main window
        
        # Define supported image and video file types
        filetypes = [
            ("All supported", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif *.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm"),
            ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif"),
            ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm"),
            ("JPEG files", "*.jpg *.jpeg"),
            ("PNG files", "*.png"),
            ("MP4 files", "*.mp4"),
            ("AVI files", "*.avi"),
            ("MOV files", "*.mov"),
            ("All files", "*.*")
        ]
        
        # Open file dialog
        file_path = filedialog.askopenfilename(
            title="Select Soccer Field Image or Video",
            filetypes=filetypes,
            initialdir=os.getcwd()
        )
        
        # Clean up the root window
        root.destroy()
        
        return file_path if file_path else None

    def extract_first_frame(self, video_path: str) -> Optional[np.ndarray]:
        """
        Extract the first frame from a video file.
        
        Args:
            video_path: Path to the video file
            
        Returns:
            First frame as numpy array, or None if failed
        """
        print(f"Extracting first frame from video: {os.path.basename(video_path)}")
        
        # Open video capture
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Error: Could not open video file '{video_path}'")
            return None
            
        # Read the first frame
        ret, frame = cap.read()
        
        # Clean up
        cap.release()
        
        if ret:
            print(f"Successfully extracted first frame (size: {frame.shape[1]}x{frame.shape[0]})")
            return frame
        else:
            print("Error: Could not read first frame from video")
            return None

    def is_video_file(self, file_path: str) -> bool:
        """
        Check if the file is a video file based on extension.
        
        Args:
            file_path: Path to the file
            
        Returns:
            True if file is a video, False otherwise
        """
        video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm', '.m4v', '.3gp'}
        file_extension = os.path.splitext(file_path.lower())[1]
        return file_extension in video_extensions

    def run(self, media_path: str = None):
        """
        Main function to run the homography program.
        
        Args:
            media_path: Optional path to image or video file. If None, opens file dialog.
        """
        # If no media path provided, open file selection dialog
        if media_path is None:
            print("Opening file selection dialog...")
            media_path = self.select_media_file()
            
            if media_path is None:
                print("No file selected. Exiting...")
                return
                
            print(f"Selected file: {media_path}")
        
        # Check if it's a video file
        if self.is_video_file(media_path):
            print("Video file detected - setting up for real-time processing...")
            
            # Open video capture
            self.video_capture = cv2.VideoCapture(media_path)
            if not self.video_capture.isOpened():
                print(f"Error: Could not open video file '{media_path}'")
                return
                
            self.is_video = True
            
            # Extract first frame for point selection
            ret, first_frame = self.video_capture.read()
            if not ret:
                print("Error: Could not read first frame from video")
                return
                
            # Set the first frame as our reference image for point selection
            self.original_image = first_frame
            
            # Create resized version for display
            self.display_image = self.resize_for_display(first_frame.copy())
            
            print(f"Video loaded: {media_path}")
            print("Select zoom region on the first frame, then press 'z' for real-time video")
            
        else:
            print("Image file detected - loading directly...")
            self.is_video = False
            # Load the image normally
            if not self.load_image(media_path):
                return
            
        # Create window and set mouse callback
        cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)
        
        # Initial display
        self.update_display()
        
        print("\n" + "="*60)
        print("SOCCER FIELD HOMOGRAPHY TOOL")
        print("="*60)
        print("Instructions:")
        print("Real-Time Soccer Zoom Tool:")
        print("1. Click points around the area you want to track")
        print("   (minimum 2 points, e.g., corners around where ball appears)")
        print("2. Press 'z' to start real-time video with zoom tracking")
        print("3. During video: SPACEBAR=play/pause, ESC=stop")
        print()
        print("Controls:")
        print("- Press 'r' to reset points")
        print("- Press '+'/'-' to zoom in/out display")
        print("- Press 'i' to hide/show instruction text")
        print("- Press 'q' to quit")
        print("="*60)
        
        # Main event loop
        while True:
            key = cv2.waitKey(1) & 0xFF
            
            # Quit on 'q' key
            if key == ord('q'):
                break
                
            # Reset points on 'r' key
            elif key == ord('r'):
                self.reset_points()
                

                
            # Zoom in on '+' or '=' key
            elif key == ord('+') or key == ord('='):
                self.zoom_in()
                
            # Zoom out on '-' key
            elif key == ord('-'):
                self.zoom_out()
                
            # Toggle instructions on 'i' key
            elif key == ord('i'):
                self.toggle_instructions()
                
            # Define zoom region on 'z' key
            elif key == ord('z'):
                self.define_zoom_region()
                
        # Clean up
        if self.video_capture is not None:
            self.video_capture.release()
        cv2.destroyAllWindows()
        print("Program ended.")


def main():
    """Main function to run the soccer homography tool with file selection."""
    print("Soccer Field Homography Tool")
    print("============================")
    print()
    print("This tool will open a file dialog to select your soccer field image or video.")
    print("Supported image formats: JPG, JPEG, PNG, BMP, TIFF")
    print("Supported video formats: MP4, AVI, MOV, MKV, WMV, FLV, WEBM")
    print()
    print("For videos: The first frame will be automatically extracted for analysis.")
    print()
    
    # Create homography tool instance
    homography_tool = SoccerFieldHomography()
    
    # Run with file dialog (no media path specified)
    homography_tool.run()


if __name__ == "__main__":
    main()
