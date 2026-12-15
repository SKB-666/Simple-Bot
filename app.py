import os

import httpx
import ollama
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
MAX_MESSAGE_LENGTH = 4000
MAX_HISTORY_MESSAGES = 20


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/api/generate")
def generate():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Send a JSON object with a message field."), 400

    message = payload.get("message")
    if not isinstance(message, str) or not message.strip():
        return jsonify(error="Enter a message before generating a response."), 400
    if len(message) > MAX_MESSAGE_LENGTH:
        return jsonify(error="Messages must be 4000 characters or fewer."), 400

    try:
        response = ollama.generate(model=MODEL, prompt=message.strip())
    except ollama.ResponseError as error:
        return jsonify(error=f"Ollama could not generate a response: {error.error}"), 502
    except httpx.RequestError:
        return jsonify(
            error="Could not connect to Ollama. Make sure Ollama is running and try again."
        ), 503

    return jsonify(result=response["response"])


@app.post("/api/chat")
def chat():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Send a JSON object with a message field."), 400

    message = payload.get("message")
    if not isinstance(message, str) or not message.strip():
        return jsonify(error="Enter a message before sending."), 400
    if len(message) > MAX_MESSAGE_LENGTH:
        return jsonify(error=f"Messages must be {MAX_MESSAGE_LENGTH} characters or fewer."), 400

    history = payload.get("history", [])
    if not isinstance(history, list) or len(history) > MAX_HISTORY_MESSAGES:
        return jsonify(error=f"Chat history must contain {MAX_HISTORY_MESSAGES} messages or fewer."), 400

    messages = []
    for item in history:
        if not isinstance(item, dict):
            return jsonify(error="Each history item must include a role and content."), 400
        role = item.get("role")
        content = item.get("content")
        if (
            not isinstance(role, str)
            or role not in {"user", "assistant"}
            or not isinstance(content, str)
            or not content.strip()
        ):
            return jsonify(error="History roles must be user or assistant and content cannot be empty."), 400
        if len(content) > MAX_MESSAGE_LENGTH:
            return jsonify(error=f"History messages must be {MAX_MESSAGE_LENGTH} characters or fewer."), 400
        messages.append({"role": role, "content": content.strip()})

    messages.append({"role": "user", "content": message.strip()})

    try:
        response = ollama.chat(model=MODEL, messages=messages)
    except ollama.ResponseError as error:
        return jsonify(error=f"Ollama could not generate a response: {error.error}"), 502
    except httpx.RequestError:
        return jsonify(
            error="Could not connect to Ollama. Make sure Ollama is running and try again."
        ), 503

    return jsonify(reply=response["message"]["content"])


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
