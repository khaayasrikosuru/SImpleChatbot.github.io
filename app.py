
# ============================================
# SIMPLE AI CHATBOT USING GEMINI API
# Python + Google Gemini + Gradio
# ============================================

# 1. Install libraries
!pip install -q gradio google-genai

# 2. Import libraries
import gradio as gr
from google import genai
from google.genai import types
from getpass import getpass

# 3. Connect Gemini API
api_key = getpass("Enter your Gemini API Key: ")

client = genai.Client(api_key=api_key)

print("Gemini API connected successfully!")


# 4. Chatbot function
def chatbot(message, history):

    try:

        # Prepare conversation history
        contents = []

        for item in history:

            if isinstance(item, dict):
                role = item.get("role")
                text = item.get("content")

                if role in ["user", "assistant"] and isinstance(text, str):
                    contents.append({
                        "role": "user" if role == "user" else "model",
                        "parts": [{"text": text}]
                    })

        # Add current user message
        contents.append({
            "role": "user",
            "parts": [{"text": message}]
        })

        # Generate Gemini response
        response = client.models.generate_content(

            model="gemini-3.8-flash",

            contents=contents,

            config=types.GenerateContentConfig(
                system_instruction="""
                You are a friendly and intelligent AI assistant.

                Your responsibilities:

                1. Respond naturally to greetings.
                2. Answer general knowledge questions.
                3. Explain Artificial Intelligence and Machine Learning.
                4. Help with Python and programming.
                5. Explain difficult topics in simple language.
                6. Answer mathematics questions.
                7. Help students with studies and projects.
                8. Tell jokes and have friendly conversations.
                9. Give examples whenever useful.
                10. Maintain conversation context.

                Always be polite, friendly and helpful.
                """,

                temperature=0.7,

                max_output_tokens=1024
            )
        )

        return response.text or "Sorry, I couldn't generate a response."

    except Exception as e:

        return f"Error: {str(e)}"


# 5. Create Gradio chatbot interface
demo = gr.ChatInterface(

    fn=chatbot,

    title="🤖 Hi I am 241FA04913",

    description="""
    Welcome to My AI Assistant!

    Ask me anything about technology, education,
    programming, general knowledge or everyday life.

    Powered by Google Gemini API.
    """,

    examples=[
        "Hi, how are you?",
        "What is Artificial Intelligence?",
        "Explain Machine Learning with an example.",
        "What is Python programming?",
        "Give me some project ideas.",
        "Tell me a joke.",
        "Explain Data Structures and Algorithms.",
        "What is the difference between AI and ML?"
    ]
)


# 6. Launch chatbot
print("Starting your Gemini AI chatbot...")

demo.launch(
    share=True,
    debug=True
)
