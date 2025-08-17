import streamlit as st
import numpy as np
import cv2
from io import BytesIO
import tempfile
from streamlit_image_coordinates import streamlit_image_coordinates

st.set_page_config(page_title="Soccer Homography", layout="wide")
st.title("⚽️ Click to Select 4 Points")

def read_first_frame(video_bytes: bytes):
    """Get first frame from video."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tf:
        tf.write(video_bytes)
        temp_path = tf.name
    cap = cv2.VideoCapture(temp_path)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError("Could not read first frame from video.")
    return frame

def compute_homography(src_pts, out_width=800):
    """Compute homography matrix."""
    aspect = 68.0 / 52.5  # height/width ratio
    out_height = int(round(out_width * aspect))
    dst = np.float32([[0,0], [out_width-1, 0], [out_width-1, out_height-1], [0, out_height-1]])
    H = cv2.getPerspectiveTransform(src_pts, dst)
    return H, (out_width, out_height)

# Initialize session state
if 'points' not in st.session_state:
    st.session_state.points = []
if 'current_point' not in st.session_state:
    st.session_state.current_point = 0

# Sidebar
with st.sidebar:
    st.header("Settings")
    out_w = st.slider("Output width", 400, 1600, 800, step=50)
    
    if st.button("Reset Points"):
        st.session_state.points = []
        st.session_state.current_point = 0
        st.rerun()

# Main app
uploaded = st.file_uploader("Upload soccer video", type=["mp4", "mov", "mkv", "avi"])

if uploaded is not None:
    try:
        frame_bgr = read_first_frame(uploaded.read())
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    except Exception as e:
        st.error(str(e))
        st.stop()

    # Display image for clicking
    point_names = ["Top-Left", "Top-Right", "Bottom-Right", "Bottom-Left"]
    current_point = len(st.session_state.points)
    
    if current_point < 4:
        st.subheader(f"Click to select point {current_point + 1}/4: {point_names[current_point]}")
    else:
        st.subheader("✅ All 4 points selected!")
    
    # Create columns for image and instructions
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Display image with current points
        display_img = frame_rgb.copy()
        
        # Draw existing points
        for i, (x, y) in enumerate(st.session_state.points):
            cv2.circle(display_img, (int(x), int(y)), 15, (0,255,0), -1)
            cv2.circle(display_img, (int(x), int(y)), 15, (255,255,255), 3)
            cv2.putText(display_img, str(i+1), (int(x)+20, int(y)-20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 3)
        
        # Draw lines connecting points
        if len(st.session_state.points) >= 2:
            for i in range(len(st.session_state.points)-1):
                pt1 = (int(st.session_state.points[i][0]), int(st.session_state.points[i][1]))
                pt2 = (int(st.session_state.points[i+1][0]), int(st.session_state.points[i+1][1]))
                cv2.line(display_img, pt1, pt2, (0,255,255), 3)
        
        # Connect last point to first if we have 4 points
        if len(st.session_state.points) == 4:
            pt1 = (int(st.session_state.points[3][0]), int(st.session_state.points[3][1]))
            pt2 = (int(st.session_state.points[0][0]), int(st.session_state.points[0][1]))
            cv2.line(display_img, pt1, pt2, (0,255,255), 3)
        
        # Use streamlit_image_coordinates for click detection
        coords = streamlit_image_coordinates(display_img, key=f"image_coords_{len(st.session_state.points)}")
        
        # Handle clicks
        if coords is not None and len(st.session_state.points) < 4:
            x, y = coords["x"], coords["y"]
            # Check if this point is different from the last one (avoid duplicates)
            if not st.session_state.points or (abs(x - st.session_state.points[-1][0]) > 10 or abs(y - st.session_state.points[-1][1]) > 10):
                st.session_state.points.append((x, y))
                st.rerun()
    
    with col2:
        st.markdown("**Current Points:**")
        
        for i in range(4):
            if i < len(st.session_state.points):
                x, y = st.session_state.points[i]
                st.write(f"{i+1}. {point_names[i]}: ({int(x)}, {int(y)})")
            else:
                st.write(f"{i+1}. {point_names[i]}: Not set")
        
        # Manual input as fallback
        st.markdown("---")
        st.markdown("**Manual Input:**")
        
        img_h, img_w = frame_bgr.shape[:2]
        
        # Simple inputs for each point
        if len(st.session_state.points) < 1:
            tl_x = st.number_input("Top-Left X", 0, img_w, img_w//4, key="tl_x")
            tl_y = st.number_input("Top-Left Y", 0, img_h, img_h//4, key="tl_y")
            if st.button("Set Top-Left"):
                st.session_state.points.append((tl_x, tl_y))
                st.rerun()
        
        elif len(st.session_state.points) < 2:
            tr_x = st.number_input("Top-Right X", 0, img_w, 3*img_w//4, key="tr_x")
            tr_y = st.number_input("Top-Right Y", 0, img_h, img_h//4, key="tr_y")
            if st.button("Set Top-Right"):
                st.session_state.points.append((tr_x, tr_y))
                st.rerun()
        
        elif len(st.session_state.points) < 3:
            br_x = st.number_input("Bottom-Right X", 0, img_w, 3*img_w//4, key="br_x")
            br_y = st.number_input("Bottom-Right Y", 0, img_h, 3*img_h//4, key="br_y")
            if st.button("Set Bottom-Right"):
                st.session_state.points.append((br_x, br_y))
                st.rerun()
        
        elif len(st.session_state.points) < 4:
            bl_x = st.number_input("Bottom-Left X", 0, img_w, img_w//4, key="bl_x")
            bl_y = st.number_input("Bottom-Left Y", 0, img_h, 3*img_h//4, key="bl_y")
            if st.button("Set Bottom-Left"):
                st.session_state.points.append((bl_x, bl_y))
                st.rerun()

    # Compute homography when we have 4 points
    if len(st.session_state.points) == 4:
        st.markdown("---")
        st.subheader("✅ Homography Result")
        
        src_quad = np.float32(st.session_state.points)
        H, (Wout, Hout) = compute_homography(src_quad, out_width=out_w)
        warped = cv2.warpPerspective(frame_bgr, H, (Wout, Hout))
        
        # Show warped result
        warped_rgb = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)
        st.image(warped_rgb, caption="Warped result", use_container_width=True)
        
        # Show matrix
        st.subheader("Homography Matrix:")
        st.code(np.array2string(H, precision=6, suppress_small=True))
        
        # Downloads
        col1, col2 = st.columns(2)
        with col1:
            npy_buf = BytesIO()
            np.save(npy_buf, H)
            st.download_button("Download H (.npy)", data=npy_buf.getvalue(), file_name="homography.npy")
        
        with col2:
            ok, png_bytes = cv2.imencode('.png', warped)
            if ok:
                st.download_button("Download Image (.png)", data=png_bytes.tobytes(), file_name="warped.png")

else:
    st.info("Upload a soccer video to begin. Then click to select 4 corner points.")
