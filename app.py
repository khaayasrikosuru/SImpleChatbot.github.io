
# ============================================
# SIMPLE AI CHATBOT USING GEMINI API
# Python + Google Gemini + Gradio
# ============================================

# 1. Import libraries
import os
import gradio as gr
from google import genai
from google.genai import types

# 2. Connect Gemini API using environment variable
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY is missing. Configure it in Render Environment Variables."
    )

client = genai.Client(api_key=api_key)

print("Gemini API connected successfully!")


# 3. Chatbot function
def chatbot(message, history):

    try:
        contents = []

        # Prepare conversation history
        for item in history:

            if not isinstance(item, dict):
                continue

            role = item.get("role")
            content = item.get("content", "")

            if role not in ["user", "assistant"]:
                continue

            # Support text and text-block messages
            if isinstance(content, str):
                text = content

            elif isinstance(content, list):
                text = "\n".join(
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict)
                )

            else:
                continue

            if text.strip():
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

                Always be polite, friendly and helpful.
                """,
                max_output_tokens=1024
            )
        )

        return response.text or "Sorry, I couldn't generate a response."

    except Exception as e:
        print("Chatbot error:", e)
        return f"Sorry, something went wrong: {str(e)}"


# 4. Create Gradio chatbot interface
demo = gr.ChatInterface(
    fn=chatbot,
    title="🤖 My Gemini AI Assistant",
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


# 5. Launch application on Render
if __name__ == "__main__":

    port = int(os.environ.get("PORT", 10000))

    print("Starting Gemini AI Chatbot...")

    demo.launch(
        server_name="0.0.0.0",
        server_port=port
    )
