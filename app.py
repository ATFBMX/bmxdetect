import gradio as gr
import cv2
import numpy as np
from PIL import Image
import os
import joblib
import json # <-- Import json for persistence
from sklearn.linear_model import LogisticRegression
# ... (rest of the imports remain the same)
import torch
import torchvision.models as models
import torchvision.transforms as transforms

# --- Configuration & Globals ---
ANNOTATIONS_FILE = "bmx_annotations.json" # <--- Use JSON for persistence
MODEL_FILE = "bmx_state_classifier.joblib"
FEATURE_EXTRACTOR_FILE = "bmx_feature_scaler.joblib"
TEMP_FRAME_DIR = "temp_frames"
FRAME_SKIP = 5
IMG_SIZE = (224, 224)

# --- Global State ---
annotations = {} # In-memory store: {unique_frame_id: label}
# unique_frame_id format: "video_name_frame_index"
frame_paths = {} # {unique_frame_id: actual_path_on_disk} -> Still needed for displaying/loading frames
feature_cache = {} # {unique_frame_id: feature_vector} -> Optional optimization

# --- Feature Extraction (Keep as before) ---
# ... setup_cnn_feature_extractor, extract_features_cnn ...
# extract_features = extract_features_cnn # Recommended

# --- Annotation Handling ---
def load_annotations():
    global annotations
    if os.path.exists(ANNOTATIONS_FILE):
        try:
            with open(ANNOTATIONS_FILE, 'r') as f:
                annotations = json.load(f)
            print(f"Loaded {len(annotations)} annotations from {ANNOTATIONS_FILE}.")
        except Exception as e:
            print(f"Error loading annotations file {ANNOTATIONS_FILE}: {e}. Starting fresh.")
            annotations = {}
    else:
        print("No existing annotations file found. Starting fresh.")
        annotations = {}

def save_annotations():
    global annotations
    try:
        with open(ANNOTATIONS_FILE, 'w') as f:
            json.dump(annotations, f, indent=4) # Use indent for readability
        print(f"Saved {len(annotations)} annotations to {ANNOTATIONS_FILE}.")
    except Exception as e:
        print(f"Error saving annotations to {ANNOTATIONS_FILE}: {e}")

def process_video_for_annotation(video_path):
    # ... (video opening and error checking logic remains the same) ...
    if not video_path:
        return None, None, None, gr.Slider(interactive=False), gr.RangeSlider(interactive=False), "Please upload a video first."

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, None, None, gr.Slider(interactive=False), gr.RangeSlider(interactive=False), "Error opening video file."


    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # We sample frames, so the "index" used in sliders refers to the index
    # within the *sampled* list, not the original video frame index.
    sampled_frame_indices = list(range(0, frame_count, FRAME_SKIP))

    # Clear previous temp frames (optional)
    # ... (directory creation/clearing logic remains the same) ...

    first_frame_path = None
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    frame_paths.clear() # Clear paths for the new video
    temp_frame_ids_list = [] # Store the generated IDs in order

    print(f"Processing video for annotation: {video_name}, Frames to sample: {len(sampled_frame_indices)}")

    for i, original_frame_idx in enumerate(sampled_frame_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, original_frame_idx)
        ret, frame = cap.read()
        if not ret:
            continue

        # Use the *sampled index* (i) for UI consistency, but store original index if needed
        # unique_id = f"{video_name}_orig{original_frame_idx}_sampled{i}" # More descriptive ID
        unique_id = f"{video_name}_sampled{i}" # Simpler ID based on slider index
        frame_filename = os.path.join(TEMP_FRAME_DIR, f"{unique_id}.png")
        cv2.imwrite(frame_filename, frame)
        frame_paths[unique_id] = frame_filename # Store mapping
        temp_frame_ids_list.append(unique_id) # Store ID in order

        if i == 0:
            first_frame_path = frame_filename

    cap.release()

    if not temp_frame_ids_list:
         return None, None, None, gr.Slider(interactive=False), gr.RangeSlider(interactive=False), "Could not extract any frames."

    slider_max = len(temp_frame_ids_list) - 1
    if slider_max < 0: slider_max = 0

    print(f"Annotation setup complete. {len(temp_frame_ids_list)} sampled frames ready.")
    first_frame_img = Image.open(first_frame_path) if first_frame_path else None
    first_frame_id = temp_frame_ids_list[0] if temp_frame_ids_list else None

    # Update both the single slider and the range slider
    single_slider_update = gr.Slider(minimum=0, maximum=slider_max, value=0, step=1, label="Frame Index (Sampled)", interactive=True)
    range_slider_update = gr.RangeSlider(minimum=0, maximum=slider_max, value=(0, min(10, slider_max)), step=1, label="Select Frame Range (Sampled)", interactive=True) # Default range 0-10

    return (
        first_frame_img,
        first_frame_id,
        temp_frame_ids_list, # Store this list in state
        single_slider_update,
        range_slider_update, # <-- Output for RangeSlider
        f"Video loaded. {len(temp_frame_ids_list)} frames sampled."
    )


def get_frame_for_annotation(frame_idx, frame_ids_list_state):
     # ... (logic remains the same) ...
    if not frame_ids_list_state or frame_idx >= len(frame_ids_list_state):
        return None, None, "Invalid frame index or no frames loaded."

    # Ensure frame_idx is an integer
    try:
        frame_idx_int = int(frame_idx)
    except ValueError:
        return None, None, "Invalid frame index value."

    if frame_idx_int < 0 or frame_idx_int >= len(frame_ids_list_state):
         return None, None, "Frame index out of bounds."


    frame_id = frame_ids_list_state[frame_idx_int]
    frame_path = frame_paths.get(frame_id)

    if not frame_path or not os.path.exists(frame_path):
        return None, frame_id, f"Frame file not found for ID: {frame_id}"

    # Get current annotation if it exists
    current_label = annotations.get(frame_id, None)
    status = f"Current annotation: {current_label}" if current_label else "No annotation for this frame."

    try:
        img = Image.open(frame_path)
    except Exception as e:
        return None, frame_id, f"Error loading image file {frame_path}: {e}"


    return img, frame_id, status


def annotate_frame(frame_id, label):
    # ... (logic remains the same) ...
    if not frame_id:
        return "No frame selected to annotate."
    if not label:
        return "Please select a label (Doing Tricks / Rest)."

    annotations[frame_id] = label
    # Invalidate feature cache if annotation changes
    if frame_id in feature_cache:
        del feature_cache[frame_id]

    save_annotations() # Persist
    count = len(annotations)
    return f"Annotated frame '{frame_id}' as '{label}'. Total annotations: {count}"

# --- New Function for Range Annotation ---
def annotate_range(frame_range, label, frame_ids_list_state):
    if not frame_ids_list_state:
        return "No video loaded or frames processed yet."
    if not label:
        return "Please select a label (Doing Tricks / Rest)."
    if not frame_range or len(frame_range) != 2:
        return "Invalid frame range selected."

    start_index, end_index = int(frame_range[0]), int(frame_range[1])

    if start_index > end_index:
        return "Start index cannot be greater than end index."

    annotated_count = 0
    for i in range(start_index, end_index + 1):
        if i < len(frame_ids_list_state):
            frame_id = frame_ids_list_state[i]
            annotations[frame_id] = label
            # Invalidate feature cache
            if frame_id in feature_cache:
                del feature_cache[frame_id]
            annotated_count += 1

    if annotated_count > 0:
        save_annotations() # Persist
        total_count = len(annotations)
        return f"Annotated frames from index {start_index} to {end_index} ({annotated_count} frames) as '{label}'. Total annotations: {total_count}"
    else:
        return "No frames found in the selected range."


# --- Training (Modify to handle potential missing frame files) ---
def train_model_interface():
    global classifier, scaler

    if len(annotations) < 10: # Need minimum data
        return "Not enough annotations to train. Please annotate more frames (at least 10 recommended).", None

    print(f"Starting training with {len(annotations)} annotations...")
    X_data = []
    y_data = []
    processed_ids = [] # Keep track of which IDs we successfully processed

    # Prepare data
    for frame_id, label in annotations.items():
        features = None
        # Try getting cached feature
        if frame_id in feature_cache:
            features = feature_cache[frame_id]
        else:
            # Need to get the frame path. Frame paths might be stale if the app restarted
            # and temp files were deleted. Ideally, re-extract if path missing.
            # For simplicity here, we *require* frame_paths to be populated by
            # loading the video again in the current session if needed.
            frame_path = frame_paths.get(frame_id)
            if frame_path and os.path.exists(frame_path):
                frame = cv2.imread(frame_path)
                if frame is not None:
                    features = extract_features(frame)
                    feature_cache[frame_id] = features # Cache it
                else:
                    print(f"Warning: Could not read frame image for ID {frame_id} at path {frame_path}")
            else:
                 # Try to regenerate the frame path based on the ID pattern
                 # This assumes the unique_id format is "video_name_sampled{i}"
                 parts = frame_id.split('_sampled')
                 if len(parts) == 2:
                     temp_filename = os.path.join(TEMP_FRAME_DIR, f"{frame_id}.png")
                     if os.path.exists(temp_filename):
                         frame = cv2.imread(temp_filename)
                         if frame is not None:
                             print(f"Recovered frame for ID {frame_id} from temp directory.")
                             features = extract_features(frame)
                             feature_cache[frame_id] = features # Cache it
                             frame_paths[frame_id] = temp_filename # Update path map
                         else:
                             print(f"Warning: Found temp file for {frame_id} but couldn't read it.")
                     else:
                        print(f"Warning: Frame path missing and temp file not found for ID {frame_id}. Skipping this annotation for training.")
                 else:
                    print(f"Warning: Frame path missing for ID {frame_id} and cannot regenerate path. Skipping this annotation.")


        if features is not None:
            X_data.append(features)
            y_data.append(label) # Label is "Doing Tricks" or "Rest"
            processed_ids.append(frame_id)
        else:
             # Optionally remove annotations for which frames couldn't be loaded
             # del annotations[frame_id] # Be careful with modifying dict while iterating
             pass

    if not X_data:
        return "Could not prepare any valid data for training (check if frames are accessible).", None
    if len(X_data) < 2: # Need at least 2 samples
         return f"Only {len(X_data)} valid samples prepared. Need at least 2.", None


    print(f"Prepared {len(X_data)} samples for training.")
    X = np.array(X_data)
    y = np.array(y_data)

    # ... (Rest of training logic: scaling, splitting, fitting, saving remains the same) ...
    # Ensure we have at least two classes
    if len(np.unique(y)) < 2:
        return f"Training requires at least two different labels. Found only: {np.unique(y)} in the {len(y)} valid samples.", None

    # Data Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train/Test Split
    try:
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
    except ValueError: # Handle cases with too few samples
         X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
         if len(X_train) == 0 or len(y_train) == 0: # Ensure train set is not empty after split
             return "Not enough data for train/test split. Please add more diverse annotations.", None


    # Train Classifier
    classifier = LogisticRegression(solver='liblinear', random_state=42, class_weight='balanced')
    try:
      classifier.fit(X_train, y_train)
    except Exception as e:
        return f"Error during model fitting: {e}", None

    # Evaluate (optional)
    report = "No test data for evaluation."
    if len(X_test) > 0:
        try:
            y_pred = classifier.predict(X_test)
            report = classification_report(y_test, y_pred, zero_division=0)
            print("--- Training Evaluation ---")
            print(report)
            print("-------------------------")
            status_message = f"Training complete! Model evaluated. Ready for testing."
        except Exception as e:
            print(f"Error during evaluation: {e}")
            status_message = f"Training complete! Error during evaluation: {e}. Ready for testing."
    else:
        status_message = "Training complete! No test data split. Model trained on all valid annotations. Ready for testing."


    # Save model and scaler
    joblib.dump(classifier, MODEL_FILE)
    joblib.dump(scaler, FEATURE_EXTRACTOR_FILE)
    print(f"Model saved to {MODEL_FILE}")
    print(f"Scaler saved to {FEATURE_EXTRACTOR_FILE}")

    return status_message, report # Return report for display


# --- Prediction Logic (remains largely the same) ---
# ... load_model_for_prediction, predict_video_states ...


# --- Gradio UI ---
load_annotations() # Load existing annotations on script start

with gr.Blocks() as demo:
    gr.Markdown("# BMX Rider State Detection (Tricks vs. Rest)")
    gr.Markdown("""
    **Workflow:**
    1.  **Annotate Tab:** Upload a video, use the sliders to navigate sampled frames.
        *   Use the **top slider** and **'Save Annotation for this Frame'** button for single frames.
        *   Use the **bottom range slider** and **'Annotate Selected Range'** button for multiple frames at once.
        *   Annotations are saved to `bmx_annotations.json`.
    2.  Click **'Train Model'** when you have enough annotations. Models are saved as `.joblib` files.
    3.  **Test Tab:** Upload a new video and click **'Detect Rider States'** to use the trained model.
    """)

    # Store state between interactions
    annotation_frame_ids_state = gr.State([]) # Holds the list of unique frame IDs for the current video
    test_predictions_state = gr.State([]) # Holds predictions from test tab

    with gr.Tabs():
        # --- Annotation Tab ---
        with gr.TabItem("1. Annotate & Train"):
            with gr.Row():
                with gr.Column(scale=1):
                    video_upload_annotate = gr.Video(label="Upload Video for Annotation")
                    status_annotate = gr.Textbox(label="Status", interactive=False)
                    process_button = gr.Button("Load Video for Annotation")
                with gr.Column(scale=2):
                    frame_display_annotate = gr.Image(label="Current Frame (View Only)", type="pil", interactive=False) # View only
                    frame_slider_annotate = gr.Slider(label="Frame Index (Sampled)", interactive=False)
                    current_frame_id_annotate = gr.Textbox(label="Current Frame ID (for single annotation)", interactive=False) # For single annotation display
                    annotation_label = gr.Radio(["Doing Tricks", "Rest"], label="Label:")
                    with gr.Row():
                        annotate_button = gr.Button("Save Annotation for this Frame") # Single frame
                        annotation_feedback = gr.Textbox(label="Annotation Feedback", interactive=False, scale=2)

                    gr.Markdown("---")
                    frame_range_slider_annotate = gr.RangeSlider(label="Select Frame Range (Sampled)", interactive=False) # Range selection
                    annotate_range_button = gr.Button("Annotate Selected Range") # Range annotation button
                    annotation_range_feedback = gr.Textbox(label="Range Annotation Feedback", interactive=False)


            gr.Markdown("---")
            train_button = gr.Button("Train Model with All Annotations")
            train_status = gr.Textbox(label="Training Status", interactive=False)
            model_info = gr.Textbox(label="Training Report / Model Info", interactive=False, lines=5)


        # --- Testing Tab (remains the same) ---
        with gr.TabItem("2. Test Model"):
            # ... (UI elements remain the same) ...
            with gr.Row():
                with gr.Column(scale=1):
                    video_upload_test = gr.Video(label="Upload Video for Testing")
                    predict_button = gr.Button("Detect Rider States")
                with gr.Column(scale=2):
                    prediction_display = gr.Image(label="Example Frame with Prediction", type="pil") # Show first frame result
                    prediction_summary = gr.Textbox(label="Prediction Summary", lines=5, interactive=False)
            gr.Markdown("---")
            gr.Markdown("**(Future Work):** Display predictions frame-by-frame and allow corrections.")


    # --- Annotation Tab Logic ---
    process_button.click(
        fn=process_video_for_annotation,
        inputs=[video_upload_annotate],
        outputs=[
            frame_display_annotate,
            current_frame_id_annotate, # Display ID of first frame
            annotation_frame_ids_state, # Store list of IDs
            frame_slider_annotate,      # Update single slider
            frame_range_slider_annotate,# Update range slider
            status_annotate
        ]
    )

    # Update display when single slider changes
    frame_slider_annotate.change(
        fn=get_frame_for_annotation,
        inputs=[frame_slider_annotate, annotation_frame_ids_state],
        outputs=[frame_display_annotate, current_frame_id_annotate, status_annotate] # Update image and ID display
    )

    # Action for single frame annotation button
    annotate_button.click(
        fn=annotate_frame,
        inputs=[current_frame_id_annotate, annotation_label],
        outputs=[annotation_feedback]
    )

    # Action for range annotation button
    annotate_range_button.click(
        fn=annotate_range,
        inputs=[frame_range_slider_annotate, annotation_label, annotation_frame_ids_state],
        outputs=[annotation_range_feedback]
    )

    train_button.click(
        fn=train_model_interface,
        inputs=[],
        outputs=[train_status, model_info] # Display status and report
    )

    # --- Testing Tab Logic (remains the same) ---
    predict_button.click(
        fn=predict_video_states,
        inputs=[video_upload_test],
        outputs=[prediction_display, prediction_summary, test_predictions_state] # Store predictions
    )

# --- Launch the App ---
if __name__ == "__main__":
    # Lazy loading of CNN model is handled within extract_features_cnn
    demo.launch(debug=True)