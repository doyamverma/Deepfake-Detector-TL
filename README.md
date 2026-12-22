# Deepfake Detector

A pipeline and web app that detects faces in an image, crops them, and classifies each face as Real or AI-Manipulated using a pre-trained Hugging Face model.

## Installation

Clone the repository:

```bash
git clone https://github.com/doyamverma/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
```

Create a Virtual Environment and Install dependencies:

```bash
python -m venv venv
venv\Scripts\activate          # Windows; on Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

The first run needs an internet connection. It downloads the MediaPipe face detector into models/ and the Hugging Face classifier weights into the Hugging Face cache (a few hundred MB, one time only).

## To Test

### Web app
 
Run from the repository root:
 
```bash
streamlit run app/app.py
```
 
Upload a JPG or PNG image. For every detected face the app shows the cropped face, the scores for both classes (`Realism` and `Deepfake`) and a verdict (Real or AI-Manipulated), followed by the uploaded image. If no face is found, or the file cannot be read as an image, the app shows a message instead of a result.

### Face extraction from a video 
 
Put a video in `data/`, set `video_path` (and `frame_interval`, in seconds) at the top of `src/video_to_face_detection.py`, then run:
 
```bash
python src/video_to_face_detection.py
```
 
Frames are saved in `extracted_frames/` and face crops in `detected_faces/`. Both folders are cleared at the start of each run.

## How it works
 
```
Input image
  -> Face detection (MediaPipe BlazeFace)
  -> Face cropping (with a margin around the box)
  -> Preprocessing (Hugging Face AutoImageProcessor: resize and normalise)
  -> ViT classifier -> logits -> softmax
  -> Scores for Real / Deepfake + verdict
```
 
- **Transfer learning:** the classifier was not trained here. A pre-trained Vision Transformer was fine-tuned by its authors for this task, and this project only runs inference with it.
- **Logits and softmax:** the model outputs one raw score (logit) per class. Softmax turns them into two probabilities that add up to 1. The verdict is the class with the higher probability, so a 55/45 result means the model is barely sure.
- **Why crop the face:** the model's training data consists of face images, so the pipeline passes it a face crop instead of the whole photo. The detector and the classifier are separate models, so a missed face means no prediction.

## Model used
 
[`prithivMLmods/Deep-Fake-Detector-v2-Model`](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model)
 
| | |
|---|---|
| Type | Image classifier (Vision Transformer, fine-tuned from `google/vit-base-patch16-224-in21k`) |
| Input | A single RGB image, resized to 224x224 by the processor |
| Output labels | `Realism` and `Deepfake` (shown in the app as Real and AI-Manipulated) |
| Trained on | Face images (real faces and deepfake faces) |
| Scope | Single images only, not video |
| License | Apache 2.0 |
 
**Why this model:** its training data matches our face-crop pipeline, it works on single images, it is small enough to run on a laptop CPU, and its license allows reuse. According to its model card it may not generalise to other datasets and can perform worse on low-resolution or heavily compressed images.

## Project structure
 
```
app/app.py                        Streamlit web app
src/video_to_face_detection.py    face detection, cropping and frame extraction
src/image_classifier.py           classifier and the image pipeline (process_image)
notebooks/week_1.ipynb            Week 1 experiments (image/video basics, MediaPipe)
notebooks/week_2.ipynb            Week 2 parctice   (using model pipeline on a test face)
screenshots/                      screenshots used in this README
requirements.txt
data/, models/, extracted_frames/, detected_faces/    input or generated files, not committed
```
 
To run the Week 1 notebook, put `goat.mp4` and `goat.jpg` (or any image and video that contain a face) in `data/` and run it.

## Screenshots
 
**Interface**
 
<img src="screenshots/interface.png" width="500">
 
**Images which were on pinterest and labelled as AI-generated** (from Pinterest): the first and third are flagged as AI-Manipulated, the second is called Real.
 
<img src="screenshots/fake_1_test.png" width="500"> <img src="screenshots/fake_2_test_1.png" width="500"> <img src="screenshot/fake_3_test.png" width="500">
 
**Image with several faces** (each face is classified separately)
 
<img src="screenshots/multi_face_real_test_6.png" width="500"> 

**No face in the image**
 
<img src="screenshots/no_face_test_1.png" width="500">
 
## Test examples and observations
 
These are small, informal tests to see how the app behaves. They are **not** an accuracy measurement. Things to keep in mind:
 
- The three "fake" images were found on Pinterest and I believe they are AI-generated as it was mentioned there. The "real" faces are from personal photos.
- Several faces come from the same photo, so they are not independent samples.
- The tests mix several factors (blur, image resolution, the age of the people, head pose, a hand near the face), so I cannot tell which factor caused a given result.
 
| Test image | Source | My label | Realism | Deepfake | App verdict | Screenshots |
|---|---|---|---|---|---|---|
| fake_1 | Pinterest | fake (believed) | 0.415 | 0.585 | AI-Manipulated | [result](screenshots/fake_1_test.png), [image](screenshots/fake_1_test_1.png) |
| fake_2 | Pinterest | fake (believed) | 0.752 | 0.248 | Real | [face](screenshots/fake_2_test.png), [scores](screenshots/fake_2_test_1.png) |
| fake_3 | Pinterest | fake (believed) | 0.451 | 0.549 | AI-Manipulated | [result](screenshots/fake_3_test.png), [image](screenshots/fake_3_test_1.png) |
| group photo, face 1 | personal photo | real | 0.889 | 0.111 | Real | [result](screenshots/multi_face_real_test_1.png) |
| group photo, face 2 | personal photo | real | 0.307 | 0.693 | AI-Manipulated | [result](screenshots/multi_face_real_test_2.png) |
| group photo, face 3 | personal photo | real | 0.913 | 0.087 | Real | [result](screenshots/multi_face_real_test_3.png) |
| group photo, face 4 | personal photo | real | 0.760 | 0.240 | Real | [result](screenshots/multi_face_real_test_4.png) |
| group photo, face 5 | personal photo | real | 0.094 | 0.906 | AI-Manipulated | [result](screenshots/multi_face_real_test_5.png) |
| blurry photo, face 1 | personal photo (old, low resolution, two children) | real | 0.275 | 0.725 | AI-Manipulated | [result](screenshots/blurry_test.png) |
| blurry photo, face 2 | same photo | real | 0.331 | 0.669 | AI-Manipulated | [result](screenshots/blurry_test_1.png) |
| non-frontal face | personal photo (head turned down, hand near the face) | real | 0.174 | 0.826 | AI-Manipulated | [result](screenshots/non_frontal_test.png), [image](screenshots/non_frontal_test_1.png) |
| room photo (no person) | personal photo | n/a | n/a | n/a | "No face detected" warning | [screenshot](screenshots/no_face_test_1.png) |
 
What I observed:
 
- **Images I believe are fake:** two of the three were flagged, but only just (58.5% and 54.9%). The third, a clear close-up of a frontal face, was called Real at 75.2%, so the model missed it.
- **Real faces:** of the 8 real faces tested, 3 were called Real and 5 were flagged AI-Manipulated. The three called Real (group photo faces 1, 3 and 4) were clear and roughly frontal.
- **Poor image quality or pose:** every real face in the blurry and non-frontal tests was flagged (3 of 3), which matches the model card's warning about low-quality images. One clear, frontal, smiling face in the group photo (face 5) was also flagged, at 90.6%, and its crop includes part of another person's head.
- **No face:** the app shows a warning and no verdict.
- In these tests the model did not separate real from fake reliably, and its scores for fakes were close to 50/50. With so few images, so many confounds and uncertain labels, I cannot say how often it is right. A larger labelled set and a controlled blur/compression test are planned for Week 3.
 
## Limitations
 
- The classifier was trained on a particular set of fake faces. Fakes from other generators or editing methods may be missed (in my tests it called one fake image, a clear frontal close-up, Real at 75%), and real photos that look unlike its training data may be flagged.
- Quality and pose matter: small, blurry, compressed, side-on or partly hidden faces give unreliable scores (also stated in the model card). In my informal tests, all real faces that were blurry or non-frontal were flagged as AI-Manipulated, but I have not yet measured this with a controlled test.
- The face detector can miss faces that are far away, and it can occasionally detect a face where there is none (I saw this on a blurry frame).
- Images only. Video support (frame sampling and aggregating scores) is planned for Week 3.
- A confidence score is not a probability that the image is truly fake. It only reflects how strongly the model leans one way.
 
## Progress
 
**Week 1:** I set up a virtual environment and installed the dependencies. I used OpenCV and matplotlib to perform operations on images and videos (numpy is a dependency of OpenCV). After getting comfortable with OpenCV, I learnt about MediaPipe and took a little help from AI to figure out the MediaPipe code. I used the BlazeFace model to detect faces in a video, saved the extracted frames and the cropped faces to directories, and displayed boxes around the detected faces. I tested it on a family celebration video that is not shown here because it is personal, where the model missed faces far from the camera and once detected a face in a blurry, blank frame. WORKING: frame extraction and MediaPipe face detection and cropping, now also as a script in `src/`.
 
**Week 2:** I learnt how pre-trained models are loaded and run (Hugging Face Transformers, preprocessing, logits, softmax). I chose a pre-trained deepfake detector, wrote a classifier around it, joined it with the Week 1 face detection into one image pipeline, and built a Streamlit app that handles single faces, several faces, images with no face and unreadable files. WORKING: image deepfake detection web app.





### 📖 Detailed Description

AI-generated faces and deepfake videos are everywhere today. In this project, you will build a **Deepfake Detection Web App** that takes an image or short video, extracts faces frame-by-frame, and predicts whether the media is **Real or AI-Manipulated**, highlighting suspicious confidence scores.

**1st-Year Friendly Approach:** You do **not** need to train massive Vision Transformers from scratch! You will start by learning how face detection and pre-trained deep learning models work (using HuggingFace / PyTorch), build an end-to-end **Streamlit or Gradio web app**, and then optionally fine-tune or compare two models in Week 3.

### 🎯 Pre-requisites & What You’ll Learn

- **Pre-requisites:** Basic Python. Curiosity about AI & Computer Vision—all ML/PyTorch basics are covered in Week 1!
- **What You’ll Learn:** Video/image processing with OpenCV, face cropping (MediaPipe/MTCNN), using pre-trained CNN/ViT deepfake classifiers from HuggingFace, evaluating accuracy/false positives, and deploying an interactive AI demo.
### 📅 4-Week Roadmap (Learn + Build)

- **Week 1 — Python CV & ML Foundations (Learn)**
    - Set up Python, Google Colab (free GPU!), OpenCV, and PyTorch/HuggingFace `transformers`.
    - Learn how images are represented as tensors and how CNNs / Vision Transformers classify images.
    - *Milestone:* Load a sample video, extract frames, and crop faces automatically using OpenCV/MediaPipe.
- **Week 2 — Pre-Trained Detector MVP (Core MVP)**
    - Run an open-source pre-trained deepfake image/face classifier (from HuggingFace) on cropped faces.
    - Build a simple **Streamlit** app where a user uploads an image and gets a Real vs. Fake confidence score.
    - *Milestone:* Working image deepfake detector web app.
- **Week 3 — Video Analysis & Model Comparison (Tinker Twist)**
    - Extend the pipeline to short videos: sample N frames, run face detection + classification on each, and aggregate scores across time.
    - Test on a small public benchmark subset (e.g., FaceForensics++ samples or Celeb-DF) and visualize where the model succeeds or fails.
    - *Milestone:* Video-ready detector + accuracy/confusion matrix report.
- **Week 4 — Polish, Deploy & Demo**
    - Deploy your app to **HuggingFace Spaces** or **Streamlit Cloud** (free!).
    - Write a clear README explaining the pipeline and record your 2-minute demo video.

---

### 📚 Learning & Implementation Resources

- **Deep Learning Basics (Beginner-Friendly):** 3Blue1Brown — Neural Networks · PyTorch 60-Minute Blitz
- **Pre-Trained Models & Hosting:** HuggingFace Transformers Docs · Streamlit Quickstart
- **Face Extraction:** MediaPipe Face Detector (Python)
- **Datasets (Small Samples):** Kaggle Deepfake Detection Datasets

---

### 📦 Deliverables

- [ ]  End-to-end face-extraction + Real/Fake classification pipeline (image + short video)
- [ ]  Deployed Streamlit / HuggingFace Spaces web app
- [ ]  GitHub repo with accuracy notes + 2-minute demo video
