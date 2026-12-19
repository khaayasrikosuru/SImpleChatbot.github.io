
# ============================================
# FAST GEMINI AI CHATBOT
# Python + Gemini API + Gradio
# ============================================

import os
import time
import gradio as gr
from google import genai
from google.genai import types

# 1. Connect Gemini API
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY is missing!")

client = genai.Client(api_key=api_key)

print("Gemini API connected successfully!")


# 2. Chatbot function with streaming
def chatbot(message, history):

    start_time = time.perf_counter()

    try:
        contents = []

        # Keep only the latest 6 messages
        for item in history[-6:]:

            if not isinstance(item, dict):
                continue

            role = item.get("role")
            content = item.get("content", "")

            if role not in ["user", "assistant"]:
                continue

            if isinstance(content, str):
                text = content

            elif isinstance(content, list):
                text = "\n".join(
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict)
                    and isinstance(part.get("text"), str)
                )

            else:
                continue

            if text.strip():
                contents.append({
                    "role": "user" if role == "user" else "model",
                    "parts": [{"text": text}]
                })

        # Add current question
        contents.append({
            "role": "user",
            "parts": [{"text": message}]
        })

        # Generate streaming response
        stream = client.models.generate_content_stream(

            model="gemini-3.5-flash-lite",

            contents=contents,

            config=types.GenerateContentConfig(

                system_instruction="""
                You are a friendly and intelligent AI assistant.

                Answer all types of general questions.

                Respond naturally to greetings.

                Explain AI, ML, Python and programming.

                Help students with studies and projects.

                Explain concepts using simple language.

                Give examples whenever useful.

                Keep answers clear and helpful.
                """,

                thinking_config=types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.MINIMAL
                ),

                max_output_tokens=512
            )
        )

        answer = ""
        first_chunk_time = None

        for chunk in stream:

            if chunk.text:

                if first_chunk_time is None:
                    first_chunk_time = time.perf_counter()

                    print(
                        "Time to first response:",
                        round(first_chunk_time - start_time, 2),
                        "seconds"
                    )

                answer += chunk.text

                # Display response immediately
                yield answer

        total_time = time.perf_counter() - start_time

        print(
            "Total response time:",
            round(total_time, 2),
            "seconds"
        )

        if not answer:
            yield "Sorry, I couldn't generate a response."

    except Exception as e:

        print("Chatbot error:", str(e))
        yield f"Error: {str(e)}"


# 3. Create chatbot interface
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
        "What is Machine Learning?",
        "Explain Artificial Intelligence.",
        "What is Python?",
        "Tell me a joke.",
        "Give me some project ideas."
    ]
)


# 4. Launch application
if __name__ == "__main__":

    port = int(os.environ.get("PORT", 10000))

    demo.launch(
        server_name="0.0.0.0",
        server_port=port
    )
