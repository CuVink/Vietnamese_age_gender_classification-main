import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
from PIL import Image, ImageTk, ImageDraw, ImageFont
import threading
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO
import torchvision.transforms as transforms
import time
from queue import Queue, Empty

class MultiTaskCNN(nn.Module):
    def __init__(self, num_age_classes=7, num_gender_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.flatten = nn.Flatten()
        self.shared_fc = nn.Sequential(
            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
        )
        self.age_head = nn.Linear(256, num_age_classes)
        self.gender_head = nn.Linear(256, num_gender_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.flatten(x)
        x = self.shared_fc(x)
        age_logits = self.age_head(x)
        gender_logits = self.gender_head(x)
        return gender_logits, age_logits

class EmotionCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

class FaceQuizzingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Quizzing - AI Face Analysis")
        self.root.geometry("1200x800")
        self.root.configure(bg='#f0f0f0')
        
        # Variables
        self.camera_active = False
        self.cap = None
        self.current_image = None
        self.face_results = []
        
        # Performance optimization variables
        self.display_fps = 30  # Target display FPS
        self.process_fps = 5   # AI processing FPS (lower to reduce CPU load)
        self.frame_queue = Queue(maxsize=2)  # Limit queue size
        self.last_process_time = 0
        self.last_display_time = 0
        self.frame_skip_counter = 0
        self.processing_frame = False
        
        # Initialize models
        self.init_models()
        
        # Setup UI
        self.setup_ui()
        
    def init_models(self):
        """Initialize AI models"""
        try:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            
            # Load YOLOv8 Face Detector
            self.face_detector = YOLO("custom_yolov8n_final.pt")
            if torch.cuda.is_available():
                self.face_detector.to("cuda")
            
            # Load Age-Gender Model
            self.age_gender_model = MultiTaskCNN()
            self.age_gender_model.load_state_dict(torch.load("multitask_model.pth", map_location=self.device))
            self.age_gender_model.eval().to(self.device)
            
            # Load Emotion Model
            self.emotion_model = EmotionCNN(num_classes=3)
            self.emotion_model.load_state_dict(torch.load("best_emotion_model.pth", map_location=self.device))
            self.emotion_model.eval().to(self.device)
            
            # Labels
            self.age_labels = ["0-2", "3-9", "10-19", "20-29", "30-39", "40-59", "60+"]
            self.gender_labels = ["Female", "Male"]
            self.emotion_labels = ["Negative", "Neutral", "Positive"]
            
            # Transforms
            self.transform = transforms.Compose([
                transforms.Resize((128, 128)),
                transforms.ToTensor(),
                transforms.Normalize([0.5]*3, [0.5]*3)
            ])
            
            self.emotion_transform = transforms.Compose([
                transforms.Grayscale(num_output_channels=1),
                transforms.Resize((48, 48)),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5])
            ])
            
            self.models_loaded = True
            
        except Exception as e:
            messagebox.showerror("Model Loading Error", f"Error loading models: {str(e)}")
            self.models_loaded = False
    
    def setup_ui(self):
        """Setup the user interface"""
        # Title
        title_frame = tk.Frame(self.root, bg='#2c3e50', height=80)
        title_frame.pack(fill='x', pady=(0, 10))
        title_frame.pack_propagate(False)
        
        title_label = tk.Label(title_frame, text="🎯 Face Analyzer", 
                              font=('Arial', 24, 'bold'), 
                              fg='white', bg='#2c3e50')
        title_label.pack(expand=True)
        
        # Control buttons
        control_frame = tk.Frame(self.root, bg='#f0f0f0')
        control_frame.pack(pady=10)
        
        self.upload_btn = tk.Button(control_frame, text="📷 Upload Image", 
                                   font=('Arial', 12, 'bold'),
                                   bg='#3498db', fg='white',
                                   padx=20, pady=10,
                                   command=self.upload_image)
        self.upload_btn.pack(side='left', padx=10)
        
        self.camera_btn = tk.Button(control_frame, text="📹 Open Camera", 
                                   font=('Arial', 12, 'bold'),
                                   bg='#e74c3c', fg='white',
                                   padx=20, pady=10,
                                   command=self.toggle_camera)
        self.camera_btn.pack(side='left', padx=10)
        

        
        # Main content frame
        main_frame = tk.Frame(self.root, bg='#f0f0f0')
        main_frame.pack(fill='both', expand=True, padx=20, pady=10)
        
        # Left panel - Image display
        left_frame = tk.LabelFrame(main_frame, text="📸 Image Display", 
                                  font=('Arial', 12, 'bold'),
                                  bg='#f0f0f0', fg='#2c3e50')
        left_frame.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        self.image_label = tk.Label(left_frame, text="Upload an image or open camera to start",
                                   font=('Arial', 14), fg='#7f8c8d',
                                   bg='white', width=50, height=20,
                                   relief='sunken', bd=2)
        self.image_label.pack(padx=10, pady=10, fill='both', expand=True)
        
        # Right panel - Results
        right_frame = tk.LabelFrame(main_frame, text="📊 Analysis Results", 
                                   font=('Arial', 12, 'bold'),
                                   bg='#f0f0f0', fg='#2c3e50')
        right_frame.pack(side='right', fill='both', padx=(10, 0))
        right_frame.configure(width=350)
        right_frame.pack_propagate(False)
        
        # Results text area with scrollbar
        text_frame = tk.Frame(right_frame, bg="#f0f0f0")
        text_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        self.results_text = tk.Text(text_frame, font=('Consolas', 12, 'bold'),
                                   bg='white', fg="#1e2258",
                                   wrap='word', state='disabled')
        
        scrollbar = ttk.Scrollbar(text_frame, orient='vertical', command=self.results_text.yview)
        self.results_text.configure(yscrollcommand=scrollbar.set)
        
        self.results_text.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        
        # Status bar
        self.status_bar = tk.Label(self.root, text="Ready", 
                                  relief='sunken', anchor='w',
                                  bg='#ecf0f1', fg="#286199")
        self.status_bar.pack(side='bottom', fill='x')
        
        # Initial results display
        self.update_results_display("No analysis data available")
    

    
    def upload_image(self):
        """Upload and process an image"""
        file_path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.gif *.tiff")]
        )
        
        if file_path:
            self.status_bar.config(text="Processing image...")
            self.root.update()
            
            # Load and display image
            image = cv2.imread(file_path)
            if image is not None:
                self.current_image = image.copy()
                self.process_image(image)
            else:
                messagebox.showerror("Error", "Could not load the selected image")
                self.status_bar.config(text="Ready")
    
    def toggle_camera(self):
        """Toggle camera on/off"""
        if not self.camera_active:
            self.start_camera()
        else:
            self.stop_camera()
    
    def start_camera(self):
        """Start camera capture"""
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Camera Error", "Could not access camera")
            return
        
        # Optimize camera settings
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer to minimize delay
        
        self.camera_active = True
        self.camera_btn.config(text="⏹️ Stop Camera", bg='#e67e22')
        self.status_bar.config(text="Camera active")
        
        # Reset timing variables
        self.last_process_time = time.time()
        self.last_display_time = time.time()
        self.frame_skip_counter = 0
        
        # Start camera threads
        self.capture_thread = threading.Thread(target=self.camera_capture_loop, daemon=True)
        self.display_thread = threading.Thread(target=self.camera_display_loop, daemon=True)
        self.process_thread = threading.Thread(target=self.camera_process_loop, daemon=True)
        
        self.capture_thread.start()
        self.display_thread.start()
        self.process_thread.start()
    
    def stop_camera(self):
        """Stop camera capture"""
        self.camera_active = False
        if self.cap:
            self.cap.release()
        
        self.camera_btn.config(text="📹 Open Camera", bg='#e74c3c')
        self.status_bar.config(text="Camera stopped")
        
        # Clear display
        self.image_label.config(image='', text="Upload an image or open camera to start")
        self.update_results_display("No analysis data available")
    
    def camera_capture_loop(self):
        """Separate thread for capturing frames"""
        while self.camera_active:
            ret, frame = self.cap.read()
            if ret:
                # Clear old frames and add new one
                try:
                    while not self.frame_queue.empty():
                        self.frame_queue.get_nowait()
                except Empty:
                    pass
                
                try:
                    self.frame_queue.put_nowait(frame)
                except:
                    pass  # Queue full, skip frame
            else:
                break
    
    def camera_display_loop(self):
        """Separate thread for displaying frames at high FPS"""
        while self.camera_active:
            current_time = time.time()
            
            # Control display FPS
            if current_time - self.last_display_time >= 1.0 / self.display_fps:
                try:
                    frame = self.frame_queue.get_nowait()
                    self.current_image = frame.copy()
                    
                    # Display frame with existing face detection results
                    display_frame = self.draw_face_results(frame)
                    self.root.after(0, lambda: self.update_image_display(display_frame))
                    
                    self.last_display_time = current_time
                    
                except Empty:
                    pass  # No frame available
            
            time.sleep(0.001)  # Small sleep to prevent excessive CPU usage
    
    def camera_process_loop(self):
        """Separate thread for AI processing at lower FPS"""
        while self.camera_active:
            current_time = time.time()
            
            # Control AI processing FPS
            if current_time - self.last_process_time >= 1.0 / self.process_fps and not self.processing_frame:
                try:
                    frame = self.frame_queue.get_nowait()
                    self.processing_frame = True
                    
                    # Process frame in background
                    threading.Thread(target=self.process_frame_async, args=(frame,), daemon=True).start()
                    
                    self.last_process_time = current_time
                    
                except Empty:
                    pass  # No frame available
            
            time.sleep(0.01)  # Sleep to prevent excessive CPU usage
    
    def process_frame_async(self, frame):
        """Process frame asynchronously"""
        try:
            self.process_image_fast(frame)
        finally:
            self.processing_frame = False
    
    def draw_face_results(self, frame):
        """Draw face detection results on frame"""
        display_frame = frame.copy()
        
        for face in self.face_results:
            x1, y1, x2, y2 = face['bbox']
            
            # Draw bounding box
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f"Face{face['id']}"
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(display_frame, (x1, y1-text_height-10), (x1+text_width, y1), (0, 255, 0), -1)
            cv2.putText(display_frame, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        return display_frame
    
    def process_image_fast(self, image):
        """Optimized image processing for real-time"""
        if not self.models_loaded:
            return
        
        try:
            # Convert to RGB for YOLO
            img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Resize image for faster processing
            height, width = img_rgb.shape[:2]
            if width > 640:
                scale = 640 / width
                new_width = 640
                new_height = int(height * scale)
                img_rgb = cv2.resize(img_rgb, (new_width, new_height))
                resize_scale = 1 / scale
            else:
                resize_scale = 1
            
            # Face detection with optimized settings
            results = self.face_detector.predict(img_rgb, 
                                               device=0 if torch.cuda.is_available() else "cpu",
                                               verbose=False,
                                               conf=0.5,
                                               iou=0.5)[0]
            
            self.face_results = []
            face_count = 0
            
            for box in results.boxes:
                face_count += 1
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Scale back coordinates if image was resized
                if resize_scale != 1:
                    x1, y1, x2, y2 = int(x1 * resize_scale), int(y1 * resize_scale), int(x2 * resize_scale), int(y2 * resize_scale)
                
                # Extract face crop from original image
                face_crop = image[y1:y2, x1:x2]
                if face_crop.size == 0:
                    continue
                
                # Age & Gender prediction
                face_img_rgb = Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))
                face_tensor = self.transform(face_img_rgb).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    gender_logits, age_logits = self.age_gender_model(face_tensor)
                    gender_pred = torch.argmax(gender_logits, 1).item()
                    age_pred = torch.argmax(age_logits, 1).item()
                
                # Emotion prediction
                gray_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
                gray_pil = Image.fromarray(gray_face)
                gray_tensor = self.emotion_transform(gray_pil).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    emotion_logits = self.emotion_model(gray_tensor)
                    emotion_pred = torch.argmax(emotion_logits, 1).item()
                
                # Store results
                face_result = {
                    'id': face_count,
                    'bbox': (x1, y1, x2, y2),
                    'gender': self.gender_labels[gender_pred],
                    'age': self.age_labels[age_pred],
                    'emotion': self.emotion_labels[emotion_pred]
                }
                self.face_results.append(face_result)
            
            # Update results display in main thread
            self.root.after(0, self.update_results_display)
            self.root.after(0, lambda: self.status_bar.config(text=f"Processing - Found {len(self.face_results)} face(s)"))
            
        except Exception as e:
            self.root.after(0, lambda: self.update_results_display(f"Error processing image: {str(e)}"))
    
    def process_image(self, image):
        """Process image for uploaded images (full processing)"""
        if not self.models_loaded:
            self.update_results_display("Models not loaded properly")
            return
        
        try:
            # Convert to RGB for YOLO
            img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Face detection
            results = self.face_detector.predict(img_rgb, device=0 if torch.cuda.is_available() else "cpu")[0]
            
            self.face_results = []
            processed_image = image.copy()
            
            face_count = 0
            for box in results.boxes:
                face_count += 1
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Extract face crop
                face_crop = image[y1:y2, x1:x2]
                if face_crop.size == 0:
                    continue
                
                # Age & Gender prediction
                face_img_rgb = Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))
                face_tensor = self.transform(face_img_rgb).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    gender_logits, age_logits = self.age_gender_model(face_tensor)
                    gender_pred = torch.argmax(gender_logits, 1).item()
                    age_pred = torch.argmax(age_logits, 1).item()
                
                # Emotion prediction
                gray_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
                gray_pil = Image.fromarray(gray_face)
                gray_tensor = self.emotion_transform(gray_pil).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    emotion_logits = self.emotion_model(gray_tensor)
                    emotion_pred = torch.argmax(emotion_logits, 1).item()
                
                # Store results
                face_result = {
                    'id': face_count,
                    'bbox': (x1, y1, x2, y2),
                    'gender': self.gender_labels[gender_pred],
                    'age': self.age_labels[age_pred],
                    'emotion': self.emotion_labels[emotion_pred]
                }
                self.face_results.append(face_result)
                
                # Draw bounding box and label
                cv2.rectangle(processed_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"Face{face_count}"
                
                # Calculate text size and background
                (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(processed_image, (x1, y1-text_height-10), (x1+text_width, y1), (0, 255, 0), -1)
                cv2.putText(processed_image, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            
            # Update display
            self.update_image_display(processed_image)
            self.update_results_display()
            self.status_bar.config(text=f"Processed - Found {len(self.face_results)} face(s)")
            
        except Exception as e:
            self.update_results_display(f"Error processing image: {str(e)}")
            self.status_bar.config(text="Processing error")
    
    def update_image_display(self, image):
        """Update the image display"""
        # Resize image to fit display
        height, width = image.shape[:2]
        max_height = 400
        max_width = 600
        
        if height > max_height or width > max_width:
            scale = min(max_height/height, max_width/width)
            new_width = int(width * scale)
            new_height = int(height * scale)
            image = cv2.resize(image, (new_width, new_height))
        
        # Convert to RGB and then to PhotoImage
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image_rgb)
        photo = ImageTk.PhotoImage(image_pil)
        
        # Update label
        self.image_label.config(image=photo, text="")
        self.image_label.image = photo  # Keep a reference
    
    def update_results_display(self, error_msg=None):
        """Update the results text display"""
        self.results_text.config(state='normal')
        self.results_text.delete(1.0, tk.END)
        
        if error_msg:
            self.results_text.insert(tk.END, error_msg)
        elif not self.face_results:
            self.results_text.insert(tk.END, "No faces detected in the image")
        else:
            for i, face in enumerate(self.face_results):
                result_text = f"""
═══════════════════════════════════
🧑 FACE {face['id']}
═══════════════════════════════════
👤 Gender:  {face['gender']}
🎂 Age:     {face['age']}
😊 Emotion: {face['emotion']}
📍 Position: ({face['bbox'][0]}, {face['bbox'][1]})
📏 Size:    {face['bbox'][2]-face['bbox'][0]}x{face['bbox'][3]-face['bbox'][1]}

"""
                self.results_text.insert(tk.END, result_text)
        
        self.results_text.config(state='disabled')
    
    def on_closing(self):
        """Handle application closing"""
        if self.camera_active:
            self.stop_camera()
        self.root.destroy()

def main():
    root = tk.Tk()
    app = FaceQuizzingApp(root)
    
    # Handle window closing
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    
    # Start the application
    root.mainloop()

if __name__ == "__main__":
    main()