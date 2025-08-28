import numpy as np
from PIL import Image
import streamlit as st
import cv2
import os

# ===================== SET PAGE CONFIG (MUST BE FIRST) =====================
st.set_page_config(page_title="🌤 Haze Detection AI", layout="centered")

# ===================== Account System =====================
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "users" not in st.session_state:
    st.session_state.users = {}  # store username: password

def account_system():
    if not st.session_state.authenticated:
        st.title("🔐 Login to ClearSky.AI")

        choice = st.radio("Choose an option", ["Login", "Create Account"])

        if choice == "Login":
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")

            if st.button("Login"):
                if username in st.session_state.users and st.session_state.users[username] == password:
                    st.session_state.authenticated = True
                    st.session_state.current_user = username
                    st.success("✅ Login successful!")
                    st.rerun()
                else:
                    st.error("❌ Invalid username or password")
            st.stop()

        elif choice == "Create Account":
            new_user = st.text_input("Choose a username")
            new_pass = st.text_input("Choose a password", type="password")
            confirm_pass = st.text_input("Confirm password", type="password")

            st.markdown("### 📜 PDPA Terms & Conditions")
            st.write("""
            By creating an account, you agree that:
            - This demo app does not store or share your personal data permanently.  
            - Uploaded images are processed only for haze detection and are not saved.  
            - Any image containing faces will be blurred for privacy.  
            - You can stop using this service at any time.  
            """)

            agree = st.checkbox("✅ I have read and agree to the above terms.")

            if st.button("Create Account"):
                if not new_user or not new_pass:
                    st.error("❌ Username and password cannot be empty")
                elif new_pass != confirm_pass:
                    st.error("❌ Passwords do not match")
                elif new_user in st.session_state.users:
                    st.error("❌ Username already exists")
                elif not agree:
                    st.error("❌ You must agree to the PDPA terms to create an account")
                else:
                    st.session_state.users[new_user] = new_pass
                    st.success("✅ Account created! Please login now.")
            st.stop()

# ===================== Load Face Detection Model =====================
@st.cache_resource
def load_face_detector():
    """Load face detection model with error handling"""
    try:
        # Use relative paths for deployment
        models_dir = "models"
        
        # Try different possible filenames
        prototxt_possibilities = [
            os.path.join(models_dir, "deploy.prototxt"),
            os.path.join(models_dir, "deploy.prototxt.txt"),
            os.path.join(models_dir, "deploy.txt")
        ]
        
        model_possibilities = [
            os.path.join(models_dir, "res10_300x300_ssd_iter_140000.caffemodel"),
            os.path.join(models_dir, "res10_300x300_ssd_iter_140000.caffemodel.txt")
        ]
        
        # Find the actual prototxt file
        prototxt_path = None
        for path in prototxt_possibilities:
            if os.path.exists(path):
                prototxt_path = path
                break
        
        # Find the actual model file
        model_path = None
        for path in model_possibilities:
            if os.path.exists(path):
                model_path = path
                break
        
        if not prototxt_path or not model_path:
            st.error("❌ Model files not found. Please check the models folder.")
            return None
            
        net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)
        return net
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        return None

face_net = load_face_detector()

# ===================== Haze Detection Functions =====================
def get_dark_channel(I, w=15):
    min_channel = np.min(I, axis=2)
    kernel = np.ones((w, w), np.uint8)
    dark_channel = cv2.erode(min_channel, kernel)
    return dark_channel

def analyze_dark_channel(dark_channel):
    mean_val = np.mean(dark_channel)
    if mean_val < 80:
        return "✅ No Haze Detected", mean_val
    elif 80 <= mean_val < 120:
        return "⚠️ Possible Light Haze", mean_val
    else:
        return "☁️ Heavy Haze Detected", mean_val

# ===================== Face Blurring =====================
def blur_faces_dnn(image):
    if face_net is None:
        return image, 0
        
    h, w = image.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 1.0,
                                 (300, 300), (104.0, 177.0, 123.0))
    face_net.setInput(blob)
    detections = face_net.forward()

    faces_detected = 0
    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (x1, y1, x2, y2) = box.astype("int")
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            # Ensure valid coordinates
            if x2 > x1 and y2 > y1:
                face = image[y1:y2, x1:x2]
                blurred_face = cv2.GaussianBlur(face, (51, 51), 30)
                image[y1:y2, x1:x2] = blurred_face
                faces_detected += 1
                
    return image, faces_detected

# ===================== Process Image Function =====================
def process_image(image):
    """Process image for haze detection and face blurring"""
    img_np = np.array(image.convert('RGB'))
    
    # Blur faces
    img_np, face_count = blur_faces_dnn(img_np)
    
    # Haze detection
    img_norm = cv2.normalize(img_np.astype(np.float64), None, 0, 255, cv2.NORM_MINMAX)
    dark = get_dark_channel(img_norm, w=15)
    haze_result, mean_val = analyze_dark_channel(dark)
    
    return img_np, face_count, haze_result, mean_val

# ===================== Main App =====================
def main():
    # Require login first
    account_system()
    
    st.title("🌤 ClearSky.AI - Haze Detection")
    st.markdown("Welcome! Detect haze in real time or from uploaded images.")
    
    # Sidebar menu
    option = st.sidebar.radio("Choose Mode", ("📁 Upload Image", "📷 Camera Capture"))
    
    if option == "📁 Upload Image":
        uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])
        if uploaded_file is not None:
            with st.spinner("🔍 Processing image..."):
                image = Image.open(uploaded_file)
                processed_img, face_count, haze_result, mean_val = process_image(image)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.image(processed_img, caption="Processed Image", use_column_width=True)
                with col2:
                    st.markdown("### 📊 Analysis Results")
                    if face_count > 0:
                        st.warning(f"⚠️ {face_count} face(s) detected and blurred")
                    st.success(f"**Haze Detection:** {haze_result}")
                    st.info(f"**Dark Channel Intensity:** {mean_val:.2f}")
    
    elif option == "📷 Camera Capture":
        st.markdown("### 📸 Real-Time Camera Capture")
        st.info("Take a picture with your camera for haze analysis")
        
        # Streamlit's built-in camera input
        camera_img = st.camera_input("Take a picture for haze detection")
        
        if camera_img is not None:
            with st.spinner("🔍 Processing image..."):
                image = Image.open(camera_img)
                processed_img, face_count, haze_result, mean_val = process_image(image)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.image(processed_img, caption="Captured Image", use_column_width=True)
                with col2:
                    st.markdown("### 📊 Analysis Results")
                    if face_count > 0:
                        st.warning(f"⚠️ {face_count} face(s) detected and blurred")
                    st.success(f"**Haze Detection:** {haze_result}")
                    st.info(f"**Dark Channel Intensity:** {mean_val:.2f}")

if __name__ == "__main__":
    main()