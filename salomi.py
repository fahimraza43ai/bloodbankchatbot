# ========================================
# SALOMI Standalone App - RTL Support + API Key Rotation
# Run with: uvicorn salomi:app --host 127.0.0.1 --port 8717
# Frontend: http://127.0.0.1:8717/
# ========================================
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
import google.generativeai as genai
from datetime import datetime
import os, csv, json, re, asyncio
from dotenv import load_dotenv
from typing import List

# ========================================
# 🔑 API Key Rotation Manager
# ========================================
class APIKeyRotationManager:
    """Manages multiple Gemini API keys with automatic rotation and fallback"""
    def __init__(self, api_keys: List[str]):
        self.api_keys = [key for key in api_keys if key]  # Filter empty keys
        self.current_index = 0
        self.failed_keys = {}

        if not self.api_keys:
            raise ValueError("No valid API keys provided!")

        print(f"🔑 Initialized with {len(self.api_keys)} API keys")

    def get_current_key(self) -> str:
        return self.api_keys[self.current_index]

    def rotate_to_next_key(self) -> bool:
        """Rotate to next available API key"""
        initial_index = self.current_index
        attempts = 0

        while attempts < len(self.api_keys):
            self.current_index = (self.current_index + 1) % len(self.api_keys)
            attempts += 1

            if self.current_index not in self.failed_keys:
                print(f"🔄 Rotated to API Key #{self.current_index + 1}")
                return True

            if self.current_index == initial_index and attempts > 1:
                break

        # Reset failed keys if all exhausted
        self.failed_keys.clear()
        print("♻️ All keys tried, resetting failure tracking")
        return True

    async def generate_with_fallback(self, prompt: str, timeout: int = 40) -> str:
        """Generate content with automatic fallback"""
        attempts = 0
        max_attempts = len(self.api_keys) + 1  # Try all keys at least once

        while attempts < max_attempts:
            try:
                current_key = self.get_current_key()
                genai.configure(api_key=current_key)
                model = genai.GenerativeModel("gemini-2.5-flash")

                print(f"🤖 Attempt #{attempts + 1} with API Key #{self.current_index + 1}")

                response = await asyncio.wait_for(
                    asyncio.to_thread(model.generate_content, [prompt]),
                    timeout=timeout
                )

                # Extract reply
                reply = None
                if hasattr(response, "text") and response.text:
                    reply = response.text
                elif hasattr(response, "candidates") and len(response.candidates) > 0:
                    try:
                        reply = response.candidates[0].content.parts[0].text
                    except:
                        pass

                if reply:
                    print(f"✅ Success with API Key #{self.current_index + 1}")
                    return reply.strip()

                raise Exception("No valid response generated")

            except asyncio.TimeoutError:
                print(f"⏱️ Timeout with API Key #{self.current_index + 1}")
                self.failed_keys[self.current_index] = True

            except Exception as e:
                error_msg = str(e).lower()
                print(f"❌ Error with API Key #{self.current_index + 1}: {e}")

                # Mark key as failed for quota/auth errors
                if any(x in error_msg for x in ['quota', 'limit', 'auth', 'invalid']):
                    self.failed_keys[self.current_index] = True

            # Try next key
            if not self.rotate_to_next_key():
                break

            attempts += 1

        # All attempts failed
        return "API key Run out"

# ========================================
# 🔐 CONFIG & INITIALIZATION
# ========================================
app = FastAPI(title="SALOMI AI Assistant")
load_dotenv()

# Trainer portal (same process, mounted at /trainer) — lets the owner
# edit SALOMI's knowledge/behaviour live, no restart needed. See trainer.py
from trainer import router as trainer_router
app.include_router(trainer_router)

# Load all API keys from environment
API_KEYS = []
for i in range(1, 21):  # Load up to 20 keys
    key = os.getenv(f"GEMINI_API_KEY_{i}")
    if key:
        API_KEYS.append(key)

# Also include the unnumbered GEMINI_API_KEY if present (as an extra key, not just fallback)
single_key = os.getenv("GEMINI_API_KEY")
if single_key and single_key not in API_KEYS:
    API_KEYS.append(single_key)

if not API_KEYS:
    raise ValueError("No GEMINI_API_KEY found in .env file!")

# Initialize key rotation manager
key_manager = APIKeyRotationManager(API_KEYS)

LOG_FILE = "salomi_logs.csv"
USER_FILE = "salomi_users.csv"
PROMPT_FILE = "data/salomi_prompt.json"

# ========================================
# 🧾 FILE INITIALIZATION
# ========================================
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["timestamp", "user_message", "bot_reply", "relevance"])

if not os.path.exists(USER_FILE):
    with open(USER_FILE, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["timestamp", "name", "email"])

# ========================================
# 🧠 HELPERS
# ========================================
def log_chat(user_msg, bot_reply):
    """Log conversation to CSV"""
    relevance = "Irrelevant" if "I can only help" in bot_reply else "Relevant"
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([datetime.now(), user_msg, bot_reply, relevance])

def save_user(name, email):
    """Save user information to CSV"""
    with open(USER_FILE, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([datetime.now(), name, email])

def detect_language(text):
    """Detect if text is in RTL language (Arabic)"""
    rtl_pattern = r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]'
    rtl_chars = len(re.findall(rtl_pattern, text))
    total_chars = len(re.sub(r'\s', '', text))

    if total_chars > 0 and rtl_chars / total_chars > 0.3:
        return "rtl"
    return "ltr"

# ========================================
# 🖼️🎬 IMAGE / VIDEO LIBRARY (deterministic, backend-only — no Gemini tokens spent)
# ========================================
# Entries live in data/salomi_prompt.json under "image_library" / "video_library"
# and are managed entirely from the Trainer portal (/trainer) — no code edits,
# no restart needed. Each entry's "keywords" is matched against the user's
# message (case-insensitive, first match wins). Gemini never sees this list.
def _load_training_data():
    if os.path.exists(PROMPT_FILE):
        with open(PROMPT_FILE, "r", encoding="utf-8") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return {}
    return {}

def _find_matching_media(user_message: str, library: list):
    """Deterministic keyword match — runs in Python, costs 0 Gemini tokens."""
    msg = user_message.lower()
    for entry in library:
        raw_keywords = entry.get("keywords", "")
        keywords = [k.strip() for k in raw_keywords.split(",") if k.strip()]
        for kw in keywords:
            if kw.lower() in msg and entry.get("url"):
                return entry
    return None

def find_matching_image(user_message: str, training_data: dict):
    return _find_matching_media(user_message, training_data.get("image_library", []))

def find_matching_video(user_message: str, training_data: dict):
    return _find_matching_media(user_message, training_data.get("video_library", []))

def load_system_prompt(system_data: dict):
    """Build the system prompt text from already-loaded training data"""
    uploaded_texts = system_data.get("uploaded_texts", [])
    combined_texts = "\n\n".join(
        [f"📄 {item.get('filename', '')}:\n{item.get('content', '')}" for item in uploaded_texts]
    )

    SYSTEM_PROMPT = f"""
{system_data.get('company_overview', '')}

## Trainer
{system_data.get('trainer_name', 'Unknown')}

## Additional Services
{system_data.get('additional_services', '')}

## Guidelines
{system_data.get('custom_guidelines', '')}

## Training Texts
{combined_texts}

Always be helpful, friendly, and professional. Keep responses concise but informative.
"""
    return SYSTEM_PROMPT

# ========================================
# 🏠 FRONTEND ROUTE
# ========================================
@app.get("/", response_class=HTMLResponse)
def salomi_home():
    """Serve the chatbot frontend"""
    try:
        with open("salomi.html", "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        return HTMLResponse(
            content="<h1>Error: salomi.html not found</h1>",
            status_code=404
        )

# ========================================
# 💬 CHAT ROUTE (RTL + API Key Rotation)
# ========================================
@app.post("/chat")
async def salomi_chat(request: Request):
    """Main chat endpoint with RTL support and API key rotation"""
    try:
        data = await request.json()
        user_input = data.get("message", "").strip()
        history = data.get("history", [])

        if not user_input:
            return JSONResponse({"error": "Empty message"}, status_code=400)

        # Detect user's language
        user_language = detect_language(user_input)

        training_data = _load_training_data()
        SYSTEM_PROMPT = load_system_prompt(training_data)

        # Build conversation history (last 10 messages)
        chat_history = "\n".join(
            [f"User: {m['text']}" if m["role"] == "user" else f"AI: {m['text']}"
             for m in history[-10:]]
        )

        # Language-specific instructions
        if user_language == "rtl":
            language_instruction = """
⚠️ CRITICAL RTL LANGUAGE INSTRUCTIONS - MUST FOLLOW STRICTLY:

1. USER IS WRITING IN ARABIC
2. YOU MUST RESPOND 100% IN ARABIC ONLY
3. DO NOT RESPOND IN URDU UNDER ANY CIRCUMSTANCES — SALOMI ONLY SUPPORTS ENGLISH AND ARABIC

"""
        else:
            language_instruction = """
LANGUAGE INSTRUCTIONS:
- User is speaking in English
- Respond in clear, professional English
- Format responses with markdown for clarity
"""
        # Final prompt
        prompt = f"""{SYSTEM_PROMPT}

{language_instruction}

Conversation so far:
{chat_history}

User: {user_input}

IMPORTANT FINAL INSTRUCTIONS:
- SALOMI supports ONLY two languages: English and Arabic
- If the user is writing in Arabic, your ENTIRE response must be in Arabic only
- NEVER respond in Urdu, even if the user writes in Urdu — politely ask them to continue in English or Arabic instead
- Do not mix languages under any circumstances
- Translate all English headings and terms to the target language
- Keep formatting simple and RTL-friendly
- Reply like a real human chat agent: short, natural, 2-4 sentences (or a brief bullet list) — never a long essay. Answer only what was asked, no unnecessary padding.
- Do NOT mention or paste any image/video URLs yourself — if a demo video or image is relevant, it is attached automatically after your reply. Just answer the question naturally.

AI:"""

        # Generate response with automatic key rotation
        reply = await key_manager.generate_with_fallback(prompt, timeout=40)

        # Extract and save user data if present
        match = re.search(r"<USER_DATA>\s*({.*?})\s*</USER_DATA>", reply, re.DOTALL)
        if match:
            try:
                user_data = json.loads(match.group(1))
                name = user_data.get("name", "").strip()
                email = user_data.get("email", "").strip()
                if name or email:
                    save_user(name, email)
                    print(f"👤 User data saved: {name}, {email}")
            except Exception as e:
                print(f"Could not parse user data: {e}")

        # Remove USER_DATA tag from visible reply
        reply = re.sub(r"<USER_DATA>\s*{.*?}\s*</USER_DATA>", "", reply, flags=re.DOTALL).strip()

        # ------------------------------------------------------------
        # 🖼️🎬 Inject matching image/video (backend-only, 0 extra Gemini tokens)
        # Checked against the user's own message, not Gemini's reply, so it's
        # 100% deterministic — same input always gives the same media.
        # ------------------------------------------------------------
        image_match = find_matching_image(user_input, training_data)
        if image_match:
            reply += f"\n\n![{image_match.get('caption', 'Image')}]({image_match['url']})"

        video_match = find_matching_video(user_input, training_data)
        if video_match:
            video_name = video_match.get("name", "this")
            reply += f"\n\n🎥 Want to see it in action? Here's our {video_name} video: [Watch here]({video_match['url']})"

        # Log conversation
        log_chat(user_input, reply)

        return JSONResponse({
            "reply": reply,
            "timestamp": datetime.now().isoformat(),
            "api_key_used": key_manager.current_index + 1  # For debugging
        }) 

    except Exception as e:
        print(f"Chat endpoint error: {e}")
        import traceback
        traceback.print_exc()
        return JSONResponse(
            {"error": str(e), "reply": "An error occurred. Please try again."},
            status_code=500
        )

# ========================================
# 📊 STATS ENDPOINT
# ========================================
@app.get("/stats")
async def get_salomi_stats():
    """Get basic statistics including API key status"""
    try:
        conversation_count = 0
        if os.path.exists(LOG_FILE):
            with open(LOG_FILE, 'r', encoding="utf-8") as f:
                conversation_count = sum(1 for line in f) - 1

        return JSONResponse({
            "conversations": conversation_count,
            "total_api_keys": len(key_manager.api_keys),
            "current_api_key_index": key_manager.current_index + 1,
            "failed_keys_count": len(key_manager.failed_keys),
            "log_file": LOG_FILE,
            "user_file": USER_FILE
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)