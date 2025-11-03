"""
AI Interview System with Posture Monitoring (Revised)
-------------------------------------------
Features:
- Resume-based question generation (3 questions)
- Voice answer recording with auto-stop
- Real-time posture and behavior monitoring (Running continuously throughout Q&A)
- Comprehensive scoring (0-10) using Gemini AI
- Terminal-based results display
"""

import os
import sys
import tempfile
import wave
import time
import json
import math
import threading
from datetime import datetime
from collections import defaultdict

import numpy as np
import sounddevice as sd
import cv2
import fitz
import tkinter as tk
from tkinter import filedialog

# Computer vision libraries
import mediapipe as mp

# Speech and AI
import google.generativeai as genai
from dotenv import load_dotenv

# Try importing whisper for better transcription
try:
    import whisper
    whisper_model = whisper.load_model("base")
    WHISPER_AVAILABLE = True
    print("✅ Whisper loaded successfully")
except:
    import speech_recognition as sr
    WHISPER_AVAILABLE = False
    print("⚠️ Whisper not available, using Google Speech Recognition")

# ==================== CONFIGURATION ====================
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

if not GEMINI_API_KEY:
    print("❌ GEMINI_API_KEY or GOOGLE_API_KEY not found in environment")
    # This input will be problematic in some environments, but kept for non-GUI fallback
    # GEMINI_API_KEY = input("Enter your Gemini API key: ").strip() 
    # Skipping interactive input in the revised code block for execution stability
    pass

genai.configure(api_key=GEMINI_API_KEY)
GEMINI_MODEL = "gemini-2.5-flash-lite"

# Monitoring thresholds
GAZE_LEFT_THRESHOLD = 0.40
GAZE_RIGHT_THRESHOLD = 0.60
GAZE_DOWN_THRESHOLD = 0.015
SHOULDER_TILT_THRESHOLD = 0.05
NECK_ANGLE_THRESHOLD = 18.0
HAND_MOVEMENT_THRESHOLD = 0.06

# Recording settings
MAX_RECORDING_DURATION = 120  # seconds
SILENCE_THRESHOLD = 3.0  # seconds
MIN_ANSWER_DURATION = 5.0  # seconds

# ==================== MEDIAPIPE SETUP ====================
mp_face_mesh = mp.solutions.face_mesh
mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands

# ==================== GLOBAL VARIABLES ====================
monitoring_active = False
# monitoring_data will now be a list of dictionaries, one for each question period
monitoring_data_current_q = {
    "gaze": {"center": 0, "left": 0, "right": 0, "down": 0},
    "posture": {"correct": 0, "incorrect": 0},
    "hand_movements": 0,
    "frames_analyzed": 0
}
monitoring_data_lock = threading.Lock() # Lock for thread-safe access to monitoring data

# ==================== PDF HANDLING (Unchanged) ====================
def select_pdf_file():
    """Open file dialog to select resume PDF"""
    try:
        root = tk.Tk()
        root.withdraw()
        print("\n📂 Please select your resume PDF...")
        pdf_path = filedialog.askopenfilename(
            title="Select Resume PDF",
            filetypes=[("PDF files", "*.pdf")]
        )
        root.destroy()
        
        if not pdf_path:
            pdf_path = input("❌ No file selected. Enter PDF path manually: ").strip()
        
        return pdf_path
    except Exception as e:
        print(f"⚠️ Error opening file dialog: {e}")
        return input("Enter resume PDF path manually: ").strip()

def extract_text_from_pdf(pdf_path):
    """Extract text content from PDF file"""
    try:
        with fitz.open(pdf_path) as doc:
            text = "\n".join([page.get_text("text") for page in doc])
        print(f"✅ Extracted {len(text)} characters from resume")
        return text.strip()
    except Exception as e:
        print(f"❌ Error extracting text from PDF: {e}")
        return ""

# ==================== GEMINI API CALLS (Unchanged) ====================
def call_gemini(prompt, temperature=0.7):
    """Call Gemini API with error handling"""
    try:
        model = genai.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=temperature,
                max_output_tokens=2048
            )
        )
        return response.text.strip()
    except Exception as e:
        print(f"❌ Gemini API error: {e}")
        return f"Error: {e}"

def generate_questions_from_resume(resume_text):
    """Generate exactly 3 interview questions from resume"""
    prompt = f"""
As an expert technical interviewer, analyze this resume and generate EXACTLY 3 relevant interview questions.

RESUME:
{resume_text[:2000]}

REQUIREMENTS:
- Generate exactly 3 questions
- 2 theoretical/technical questions about their skills
- 1 coding/problem-solving question (easy level)
- Make questions specific to their background
- Keep questions clear and concise

FORMAT (return only the numbered questions):
1. [First question]
2. [Second question]
3. [Third question]

Generate the questions now:
"""
    
    print("\n🔄 Generating questions from resume using Gemini...")
    response = call_gemini(prompt, temperature=0.8)
    
    # Parse questions
    questions = []
    lines = response.split('\n')
    for line in lines:
        line = line.strip()
        if line and (line[0].isdigit() or line.startswith('**')):
            # Clean question text
            question = line.split('.', 1)[-1].strip()
            question = question.replace('**', '').replace('*', '').strip()
            if len(question) > 20:
                questions.append(question)
    
    # Ensure we have exactly 3 questions
    questions = questions[:3]
    
    if len(questions) < 3:
        print("⚠️ Generated fewer than 3 questions, adding generic ones...")
        while len(questions) < 3:
            questions.append("Tell me about your experience with the technologies mentioned in your resume.")
    
    print(f"✅ Generated {len(questions)} questions")
    return questions

# ==================== AUDIO RECORDING (Unchanged) ====================
def detect_speech_activity(audio_chunk, threshold=0.015):
    """Detect if there's speech in audio chunk"""
    if len(audio_chunk) == 0:
        return False
    rms = np.sqrt(np.mean(audio_chunk ** 2))
    return rms > threshold

def record_audio_with_auto_stop():
    """Record audio with smart auto-stop on silence"""
    samplerate = 16000
    chunk_duration = 0.1
    chunk_size = int(samplerate * chunk_duration)
    
    audio_buffer = []
    silence_counter = 0.0
    total_duration = 0.0
    is_recording = True
    
    print("\n🎙️ Recording started... Speak your answer!")
    print(f"📍 Will auto-stop after {SILENCE_THRESHOLD}s of silence")
    
    def audio_callback(indata, frames, time_info, status):
        if status:
            print(f"Audio status: {status}")
        audio_buffer.append(indata.copy())
    
    try:
        with sd.InputStream(samplerate=samplerate, channels=1, 
                           callback=audio_callback, blocksize=chunk_size):
            
            while is_recording and total_duration < MAX_RECORDING_DURATION:
                time.sleep(chunk_duration)
                total_duration += chunk_duration
                
                if len(audio_buffer) > 0:
                    latest_chunk = audio_buffer[-1].flatten()
                    has_speech = detect_speech_activity(latest_chunk)
                    
                    if has_speech:
                        silence_counter = 0.0
                        print("🗣️", end="", flush=True)
                    else:
                        silence_counter += chunk_duration
                        if silence_counter > 0.5:
                            print(".", end="", flush=True)
                    
                    # Auto-stop conditions
                    if (total_duration >= MIN_ANSWER_DURATION and 
                        silence_counter >= SILENCE_THRESHOLD):
                        print(f"\n⏹️ Auto-stopped after {SILENCE_THRESHOLD}s silence")
                        break
        
        print(f"\n✅ Recording completed ({total_duration:.1f}s)")
        
        if audio_buffer:
            return np.concatenate(audio_buffer, axis=0).flatten()
        return None
        
    except Exception as e:
        print(f"\n❌ Recording error: {e}")
        return None

def transcribe_audio(audio_data):
    """Transcribe audio to text"""
    if audio_data is None or len(audio_data) == 0:
        return ""
    
    # Create temporary WAV file
    temp_fd, temp_path = tempfile.mkstemp(suffix='.wav')
    os.close(temp_fd)
    
    try:
        # Convert to int16
        if audio_data.dtype == np.float32:
            audio_data = np.clip(audio_data, -1.0, 1.0)
            audio_data = (audio_data * 32767).astype(np.int16)
        
        # Save to WAV
        with wave.open(temp_path, 'wb') as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(16000)
            wav_file.writeframes(audio_data.tobytes())
        
        # Transcribe
        if WHISPER_AVAILABLE:
            print("🔄 Transcribing with Whisper...")
            result = whisper_model.transcribe(temp_path, language="en")
            transcription = result["text"].strip()
        else:
            print("🔄 Transcribing with Google Speech Recognition...")
            recognizer = sr.Recognizer()
            with sr.AudioFile(temp_path) as source:
                audio = recognizer.record(source)
            transcription = recognizer.recognize_google(audio)
        
        print(f"📝 Transcription: '{transcription[:100]}...'")
        return transcription
        
    except Exception as e:
        print(f"❌ Transcription error: {e}")
        return ""
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

# ==================== POSTURE MONITORING (Revised) ====================
def calculate_angle(v1, v2):
    """Calculate angle between two vectors"""
    dot = v1[0]*v2[0] + v1[1]*v2[1]
    n1 = math.hypot(v1[0], v1[1])
    n2 = math.hypot(v2[0], v2[1])
    if n1 == 0 or n2 == 0:
        return 0.0
    cos_angle = max(min(dot/(n1*n2), 1.0), -1.0)
    return math.degrees(math.acos(cos_angle))

def monitor_posture():
    """Monitor posture, gaze, and hand movements continuously during interview"""
    global monitoring_active, monitoring_data_current_q, monitoring_data_lock
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("⚠️ Cannot access webcam for monitoring")
        monitoring_active = False # Ensure loop terminates if camera fails
        return
    
    prev_hand_pos = None
    
    with mp_face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=1) as face_mesh, \
         mp_pose.Pose(model_complexity=1) as pose, \
         mp_hands.Hands(max_num_hands=2) as hands:
        
        print("👁️ Posture monitoring running in background...")
        
        while monitoring_active:
            ret, frame = cap.read()
            if not ret:
                print("⚠️ Video stream failed.")
                break
            
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            with monitoring_data_lock:
                monitoring_data_current_q["frames_analyzed"] += 1
            
            # ===== GAZE DETECTION =====
            face_results = face_mesh.process(rgb_frame)
            if face_results.multi_face_landmarks:
                landmarks = face_results.multi_face_landmarks[0].landmark
                
                # Eye corners and nose
                left_eye_outer = landmarks[33]
                right_eye_outer = landmarks[263]
                left_eye_y = landmarks[159].y
                right_eye_y = landmarks[386].y
                nose_y = landmarks[1].y
                
                # Calculate gaze direction
                try:
                    left_iris = landmarks[468]
                    right_iris = landmarks[473]
                    iris_x = (left_iris.x + right_iris.x) / 2
                except:
                    iris_x = (left_eye_outer.x + right_eye_outer.x) / 2
                
                eye_y_avg = (left_eye_y + right_eye_y) / 2
                looking_down = (nose_y - eye_y_avg) > GAZE_DOWN_THRESHOLD
                
                with monitoring_data_lock:
                    if looking_down:
                        monitoring_data_current_q["gaze"]["down"] += 1
                    else:
                        eye_span = right_eye_outer.x - left_eye_outer.x
                        if eye_span > 0:
                            rel_x = (iris_x - left_eye_outer.x) / eye_span
                            if rel_x < GAZE_LEFT_THRESHOLD:
                                monitoring_data_current_q["gaze"]["left"] += 1
                            elif rel_x > GAZE_RIGHT_THRESHOLD:
                                monitoring_data_current_q["gaze"]["right"] += 1
                            else:
                                monitoring_data_current_q["gaze"]["center"] += 1
            
            # ===== POSTURE DETECTION =====
            pose_results = pose.process(rgb_frame)
            if pose_results.pose_landmarks:
                pose_landmarks = pose_results.pose_landmarks.landmark
                
                # Shoulders
                left_shoulder = pose_landmarks[11]
                right_shoulder = pose_landmarks[12]
                shoulder_tilt = abs(left_shoulder.y - right_shoulder.y)
                
                # Neck angle
                left_ear = pose_landmarks[7]
                right_ear = pose_landmarks[8]
                mid_ear = ((left_ear.x + right_ear.x)/2, (left_ear.y + right_ear.y)/2)
                mid_shoulder = ((left_shoulder.x + right_shoulder.x)/2, 
                               (left_shoulder.y + right_shoulder.y)/2)
                
                neck_vec = (mid_ear[0] - mid_shoulder[0], mid_ear[1] - mid_shoulder[1])
                neck_angle = calculate_angle(neck_vec, (0, -1))
                
                # Check posture correctness
                with monitoring_data_lock:
                    if shoulder_tilt > SHOULDER_TILT_THRESHOLD or neck_angle > NECK_ANGLE_THRESHOLD:
                        monitoring_data_current_q["posture"]["incorrect"] += 1
                    else:
                        monitoring_data_current_q["posture"]["correct"] += 1
            
            # ===== HAND MOVEMENT DETECTION =====
            hands_results = hands.process(rgb_frame)
            if hands_results.multi_hand_landmarks:
                hand_landmark = hands_results.multi_hand_landmarks[0].landmark[0]
                curr_hand_pos = (hand_landmark.x, hand_landmark.y)
                
                if prev_hand_pos:
                    distance = math.hypot(curr_hand_pos[0] - prev_hand_pos[0],
                                        curr_hand_pos[1] - prev_hand_pos[1])
                    with monitoring_data_lock:
                        if distance > HAND_MOVEMENT_THRESHOLD:
                            monitoring_data_current_q["hand_movements"] += 1
                
                prev_hand_pos = curr_hand_pos
            
            # Display live feed (optional - uncomment if needed)
            # cv2.imshow("Monitoring (Press Q to stop)", frame)
            # if cv2.waitKey(1) & 0xFF == ord('q'):
            #     monitoring_active = False # Stop the main loop
            #     break
            
            time.sleep(0.03)  # ~30 fps
    
    cap.release()
    cv2.destroyAllWindows()
    print("✅ Posture monitoring thread ended.")
    sys.stdout.flush()


def reset_and_get_monitoring_data():
    """Resets the global monitoring data and returns a copy of the old data."""
    global monitoring_data_current_q, monitoring_data_lock
    with monitoring_data_lock:
        old_data = monitoring_data_current_q.copy()
        # Deep reset
        monitoring_data_current_q = {
            "gaze": {"center": 0, "left": 0, "right": 0, "down": 0},
            "posture": {"correct": 0, "incorrect": 0},
            "hand_movements": 0,
            "frames_analyzed": 0
        }
    return old_data


# ==================== INTERVIEW FLOW (Revised) ====================
def conduct_interview_question(question_num, question, resume_context):
    """Conduct a single interview question without a manual 'enter to answer' prompt."""
    
    # 1. Announce Question
    print("\n" + "="*70)
    print(f"QUESTION {question_num}/3")
    print("="*70)
    print(f"\n❓ {question}")
    
    # Reset and capture data from any idle time before the question
    # This data is discarded as it's not part of the answer period, 
    # but the reset is crucial for accurate per-question metrics.
    _ = reset_and_get_monitoring_data() 
    
    # 2. Record audio answer (This function is blocking)
    audio_data = record_audio_with_auto_stop()
    
    # 3. Capture monitoring data for this answer period and reset for next question
    question_monitoring_data = reset_and_get_monitoring_data()
    
    # 4. Transcribe answer
    answer_text = transcribe_audio(audio_data)
    
    if not answer_text:
        print("⚠️ No answer detected or transcription failed")
        answer_text = "[No answer provided]"
    
    return {
        "question": question,
        "answer": answer_text,
        "monitoring": question_monitoring_data
    }

# ==================== EVALUATION (Unchanged) ====================
def evaluate_interview(interview_data, resume_text):
    """Comprehensive evaluation using Gemini AI"""
    
    # Prepare monitoring summary
    monitoring_summary = []
    for q_data in interview_data:
        mon = q_data["monitoring"]
        total_gaze = sum(mon["gaze"].values())
        total_posture = sum(mon["posture"].values())
        
        if total_gaze > 0:
            gaze_center_pct = (mon["gaze"]["center"] / total_gaze) * 100
            gaze_away_pct = ((mon["gaze"]["left"] + mon["gaze"]["right"]) / total_gaze) * 100
            gaze_down_pct = (mon["gaze"]["down"] / total_gaze) * 100
        else:
            gaze_center_pct = gaze_away_pct = gaze_down_pct = 0
        
        if total_posture > 0:
            posture_correct_pct = (mon["posture"]["correct"] / total_posture) * 100
        else:
            posture_correct_pct = 0
        
        monitoring_summary.append({
            "gaze_center": f"{gaze_center_pct:.1f}%",
            "gaze_away": f"{gaze_away_pct:.1f}%",
            "gaze_down": f"{gaze_down_pct:.1f}%",
            "posture_correct": f"{posture_correct_pct:.1f}%",
            "hand_movements": mon["hand_movements"],
            "frames_analyzed": mon["frames_analyzed"]
        })
    
    # Build evaluation prompt
    prompt = f"""
You are an expert interview evaluator. Analyze this interview performance comprehensively.

CANDIDATE RESUME SUMMARY:
{resume_text[:1000]}

INTERVIEW QUESTIONS AND ANSWERS:
"""
    
    for i, q_data in enumerate(interview_data, 1):
        prompt += f"\nQuestion {i}: {q_data['question']}\n"
        prompt += f"Answer: {q_data['answer'][:500]}...\n"
        prompt += f"Monitoring Data: {json.dumps(monitoring_summary[i-1])}\n"
    
    prompt += """

EVALUATION CRITERIA:
1. Answer Quality (technical accuracy, depth, relevance)
2. Communication Skills (clarity, structure, conciseness)
3. Non-verbal Behavior (eye contact, posture, composure)
4. Overall Interview Performance

SCORING GUIDELINES:
- 9-10: Exceptional - Outstanding performance across all areas
- 7-8: Strong - Very good performance with minor areas for improvement
- 5-6: Satisfactory - Acceptable performance with notable improvement areas
- 3-4: Needs Improvement - Significant gaps in multiple areas
- 1-2: Poor - Major deficiencies across most criteria

Provide a comprehensive evaluation in this JSON format:
{
    "overall_score": 7.5,
    "answer_quality_score": 8,
    "communication_score": 7,
    "nonverbal_score": 7,
    "strengths": [
        "Strong technical knowledge demonstrated",
        "Clear and structured responses",
        "Good eye contact maintained"
    ],
    "weaknesses": [
        "Could provide more specific examples",
        "Occasional posture issues",
        "Some fidgeting observed"
    ],
    "detailed_feedback": "Comprehensive paragraph explaining the evaluation...",
    "recommendations": [
        "Practice providing concrete examples",
        "Work on maintaining upright posture",
        "Reduce hand movements when speaking"
    ],
    "final_verdict": "Strong candidate with good technical foundation. Recommended for next round."
}

Return ONLY the JSON object, no additional text.
"""
    
    print("\n🔄 Generating comprehensive evaluation using Gemini AI...")
    response = call_gemini(prompt, temperature=0.3)
    
    try:
        # Clean response
        response = response.strip()
        if response.startswith("```json"):
            response = response[7:]
        if response.startswith("```"):
            response = response[3:]
        if response.endswith("```"):
            response = response[:-3]
        response = response.strip()
        
        evaluation = json.loads(response)
        return evaluation
        
    except json.JSONDecodeError as e:
        print(f"⚠️ Failed to parse JSON evaluation: {e}")
        
        # Fallback evaluation
        avg_answer_quality = 5
        avg_monitoring = 5
        
        return {
            "overall_score": (avg_answer_quality + avg_monitoring) / 2,
            "answer_quality_score": avg_answer_quality,
            "communication_score": 5,
            "nonverbal_score": avg_monitoring,
            "strengths": ["Completed the interview", "Provided responses"],
            "weaknesses": ["Limited detail in answers", "Monitoring data incomplete"],
            "detailed_feedback": "The candidate completed the interview and provided responses to all questions. However, more detail and specificity would strengthen the performance.",
            "recommendations": [
                "Provide more detailed technical explanations",
                "Maintain better eye contact",
                "Practice structured answering"
            ],
            "final_verdict": "Average performance. Consider additional assessment."
        }

# ==================== DISPLAY RESULTS (Unchanged) ====================
def display_results(evaluation, interview_data):
    """Display comprehensive results in terminal"""
    
    print("\n" + "="*70)
    print("📊 INTERVIEW EVALUATION RESULTS")
    print("="*70)
    
    print(f"\n🎯 OVERALL SCORE: {evaluation['overall_score']:.1f}/10")
    print("-" * 70)
    
    print(f"\n📈 DETAILED SCORES:")
    print(f"   • Answer Quality:     {evaluation['answer_quality_score']:.1f}/10")
    print(f"   • Communication:      {evaluation['communication_score']:.1f}/10")
    print(f"   • Non-verbal Behavior: {evaluation['nonverbal_score']:.1f}/10")
    
    print(f"\n✅ STRENGTHS:")
    for strength in evaluation['strengths']:
        print(f"   • {strength}")
    
    print(f"\n⚠️ AREAS FOR IMPROVEMENT:")
    for weakness in evaluation['weaknesses']:
        print(f"   • {weakness}")
    
    print(f"\n💬 DETAILED FEEDBACK:")
    print(f"   {evaluation['detailed_feedback']}")
    
    print(f"\n📝 RECOMMENDATIONS:")
    for rec in evaluation['recommendations']:
        print(f"   • {rec}")
    
    print(f"\n🏆 FINAL VERDICT:")
    print(f"   {evaluation['final_verdict']}")
    
    print("\n" + "="*70)
    print("📊 MONITORING STATISTICS")
    print("="*70)
    
    for i, q_data in enumerate(interview_data, 1):
        mon = q_data["monitoring"]
        total_gaze = sum(mon["gaze"].values())
        total_posture = sum(mon["posture"].values())
        
        print(f"\nQuestion {i}:")
        if total_gaze > 0:
            print(f"   Gaze: {mon['gaze']['center']*100/total_gaze:.0f}% center, "
                  f"{(mon['gaze']['left']+mon['gaze']['right'])*100/total_gaze:.0f}% away, "
                  f"{mon['gaze']['down']*100/total_gaze:.0f}% down")
        if total_posture > 0:
            print(f"   Posture: {mon['posture']['correct']*100/total_posture:.0f}% correct")
        print(f"   Hand movements: {mon['hand_movements']}")
    
    print("\n" + "="*70)

# ==================== MAIN (Revised) ====================
def main():
    """Main interview flow"""
    global monitoring_active
    
    print("\n" + "="*70)
    print("🤖 AI INTERVIEW SYSTEM WITH CONTINUOUS POSTURE ANALYSIS")
    print("="*70)
    print("\nFeatures:")
    print("  ✓ Resume-based question generation (Gemini AI)")
    print("  ✓ Voice answer recording with **automatic start/stop**")
    print("  ✓ **Real-time, continuous** posture & behavior monitoring")
    print("  ✓ Comprehensive AI evaluation (0-10 score)")
    print("="*70)
    
    # Step 1: Load resume
    pdf_path = select_pdf_file()
    if not pdf_path or not os.path.exists(pdf_path):
        print("❌ Invalid PDF path. Exiting.")
        return
    
    resume_text = extract_text_from_pdf(pdf_path)
    if not resume_text:
        print("❌ Failed to extract resume text. Exiting.")
        return
    
    # Step 2: Generate questions
    questions = generate_questions_from_resume(resume_text)
    
    print("\n📝 Generated Interview Questions:")
    for i, q in enumerate(questions, 1):
        print(f"{i}. {q}")
    
    # Start continuous monitoring thread
    print("\nStarting continuous monitoring thread...")
    monitoring_active = True
    monitor_thread = threading.Thread(target=monitor_posture, daemon=True)
    monitor_thread.start()
    
    # Wait for monitoring thread to initialize (especially the camera)
    time.sleep(3) 
    
    input("\n▶️ Posture monitoring is active. Press ENTER to start the first question...")
    
    # Step 3: Conduct interview
    interview_data = []
    
    for i, question in enumerate(questions, 1):
        q_data = conduct_interview_question(i, question, resume_text)
        interview_data.append(q_data)
        
        print(f"\n✅ Question {i} completed. Preparing next question...")
        time.sleep(2) # Brief pause before next question prompt
    
    # Step 4: Stop monitoring
    monitoring_active = False
    if monitor_thread.is_alive():
        print("🛑 Waiting for posture monitoring to stop...")
        monitor_thread.join(timeout=5)
    
    # Step 5: Evaluate
    print("\n🔄 Analyzing interview performance...")
    print("   This may take 30-60 seconds...")
    
    evaluation = evaluate_interview(interview_data, resume_text)
    
    # Step 6: Display results
    display_results(evaluation, interview_data)
    
    print("\n✅ Interview completed successfully!")
    print(f"📅 Session Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Save results to JSON
    results_file = f"interview_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(results_file, 'w') as f:
        json.dump({
            "evaluation": evaluation,
            "interview_data": interview_data,
            "timestamp": datetime.now().isoformat()
        }, f, indent=2)
    
    print(f"💾 Results saved to: {results_file}")

if __name__ == "__main__":
    try:
        # Check for API Key before starting main execution
        if not GEMINI_API_KEY:
            print("Please ensure your GEMINI_API_KEY or GOOGLE_API_KEY is set in a .env file or manually entered.")
        else:
            main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Interview interrupted by user. Stopping monitoring.")
        monitoring_active = False # Ensure monitoring thread is signaled to stop
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        # Ensure monitoring stops on general error
        monitoring_active = False