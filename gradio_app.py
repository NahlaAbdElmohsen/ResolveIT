"""Gradio test UI. It talks to the FastAPI service over HTTP, so it exercises the real API.
"""
import os

import requests
import gradio as gr
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
API_KEY = os.getenv("API_KEY")
HEADERS = {"X-API-Key": API_KEY} if API_KEY else {}
TIMEOUT = 120


def call_api(path: str, payload: dict) -> dict:
    try:
        r = requests.post(f"{API_URL}{path}", json=payload, headers=HEADERS, timeout=TIMEOUT)
    except requests.exceptions.ConnectionError:
        raise RuntimeError(f"Cannot reach the API at {API_URL}. Is it running?")
    except requests.exceptions.Timeout:
        raise RuntimeError("The API took too long to respond. Please try again.")
    if r.status_code != 200:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise RuntimeError(f"API error {r.status_code}: {detail}")
    return r.json()


def respond(message, chat, session_id):
    """Generator: shows the user's message immediately, then the answer when it arrives."""
    message = (message or "").strip()
    chat = chat or []
    if not message:
        yield "", chat, session_id
        return

    chat = chat + [{"role": "user", "content": message}]
    yield "", chat, session_id

    try:
        data = call_api("/ask", {"query": message, "session_id": session_id})
    except RuntimeError as e:
        yield "", chat + [{"role": "assistant", "content": f"⚠️ {e}"}], session_id
        return

    answer = data["answer"]
    if data["sources"]:
        answer += "\n\n**Sources:** " + "; ".join(data["sources"])
    if data["suggest_ticket"]:
        answer += "\n\n_You can open a support ticket in the panel below to reach a human IT engineer._"
    yield "", chat + [{"role": "assistant", "content": answer}], data["session_id"]


def new_chat():
    return [], None, "", ""


def _bullets(items):
    return "\n".join(f"- {i}" for i in items) if items else "- None"


def make_ticket(session_id, name, contact, notes):
    if not session_id:
        return "Start a conversation first, then create a ticket."
    try:
        t = call_api(
            "/ticket",
            {
                "session_id": session_id,
                "user_name": name or None,
                "contact": contact or None,
                "additional_notes": notes or None,
            },
        )
    except RuntimeError as e:
        return f"⚠️ {e}"

    s = t["summary"]
    return (
        f"### ✅ Ticket {t['ticket_id']} created\n"
        f"**Title:** {s['title']}  \n"
        f"**Priority:** {s['priority']}  \n"
        f"**Status:** {s['current_status']}\n\n"
        f"**Issue:** {s['issue_summary']}\n\n"
        f"**Environment:** {s['environment']}\n\n"
        f"**Steps already tried**\n{_bullets(s['steps_tried'])}\n\n"
        f"**Recommended next steps for the engineer**\n{_bullets(s['recommended_next_steps'])}\n\n"
        f"**Knowledge-base sources used:** {', '.join(t['sources_consulted']) or 'None'}  \n"
        f"**Messages in conversation:** {t['message_count']}"
    )


try:
    chatbot = gr.Chatbot(type="messages", height=460, label="Conversation")
except TypeError:  # newer Gradio versions removed the `type` argument (messages format only)
    chatbot = gr.Chatbot(height=460, label="Conversation")

with gr.Blocks(title="IT Helpdesk Assistant") as demo:
    gr.Markdown(
        "# 🛠️ IT Helpdesk Assistant\n"
        "Describe your network or computer problem. The assistant answers from the company "
        "knowledge base and remembers the conversation."
    )
    session_id = gr.State(None)
    chatbot.render()
    msg = gr.Textbox(placeholder="e.g. My laptop connects to Wi-Fi but there is no internet", show_label=False)
    with gr.Row():
        send = gr.Button("Send", variant="primary")
        clear = gr.Button("New chat")

    with gr.Accordion("Not solved? Escalate to a human IT engineer", open=False):
        name = gr.Textbox(label="Your name (optional)")
        contact = gr.Textbox(label="Email or phone (optional)")
        notes = gr.Textbox(label="Anything else the engineer should know (optional)", lines=2)
        ticket_btn = gr.Button("Create support ticket")
        ticket_out = gr.Markdown()

    msg.submit(respond, [msg, chatbot, session_id], [msg, chatbot, session_id])
    send.click(respond, [msg, chatbot, session_id], [msg, chatbot, session_id])
    clear.click(new_chat, None, [chatbot, session_id, msg, ticket_out])
    ticket_btn.click(make_ticket, [session_id, name, contact, notes], ticket_out)

if __name__ == "__main__":
    demo.launch()
