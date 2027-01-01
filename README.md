# 🚀 [Tips Hindawi](https://www.tipshindawi.com/) Challenge (June–July) 2026

> 🏆 This repository is my official submission for the [ **Tips Hindawi** ](https://www.tipshindawi.com/) **Challenge (June–July) 2026**.

## 👤 Participant

| Field            | Value                                          |
| ---------------- | ---------------------------------------------- |
| Full Name        | Nahla Mohamed Abdel Mohsen                     |
| Project Name     | ResolveIT: AI-powered IT Support Assistant     |
| GitHub Username  | NahlaAbdElmohsen                               |
| Challenge Batch  | June–July 2026                                 |
| Training Program | Large Language Models (LLMs) Program           |
| Organization     | [**Edrak for Ai**](https://edrak4ai.com/en)    |

---

# 📖 Project Overview

ResolveIT is a Retrieval-Augmented Generation (RAG) based application that helps users troubleshoot network and computer problems.

The project has three parts: a RAG engine, a FastAPI backend with two main endpoints (/ask and /ticket), and a Gradio web interface for testing

---

# ✨ Features

* Safety rules in the prompt: never asks for passwords, never suggests bypassing security or company policy, and ignores instructions hidden inside documents.

* Conversation memory: each chat has a session, and follow-up messages are rewritten into standalone search queries so retrieval stays accurate.

* Support ticket summaries: `/ticket` turns the conversation into a structured summary (title, issue, environment, steps tried, status, priority, recommended next steps) for a human engineer. Tickets are saved to tickets.jsonl.

---

# 🛠️ Technologies Used

The project depeneds mainly on RAG framework and uses these technologies:
- Python: 3.13 (64 bit)

- FastAPI and Uvicorn: to build the back-end side of the project (REST API)

- Gradio: to build the front-end (GUI) side of the project

- Pydantic: for request validation and structured ticket output 

- langchain: for document loading, text splitting and prompt templates

- Google Gemini: for the chat model and for embeddings (gemini-embedding-001)

- FAISS: vector database to store documents

- PyPDF: to read pdf documents (knowledge base)

---

# ⚙️ Installation

1- Clone the repository:
`git clone https://github.com/<your-username><your-repo>.git`
`cd <your-repo>`


2- Create and activate a virtual environment
`python -m venv .venv`

### Windows (PowerShell)
`.venv\Scripts\Activate.ps1`
### macOS / Linux
`source .venv/bin/activate`

3- To install project dependencies:
`pip install -r requirements.txt`

4- To run the application:

`uvicorn api:app --port 8000`      # terminal 1 (first start builds the index)
`python gradio_app.py`            # terminal 2 -> open the printed local URL `http://127.0.0.1:7860`.

---

# 🚀 Usage

ResolveIT mainly used to answer user inquires about IT technical issues as follows:
1- user askes the chatbot a question

2- the chatbot answers based on the knowledge base in the database and mention the source name

3- if the information is insufficient, the chatbot asks a single clarifying question

4- if no source exists in KB for the inquiry, the chatbot mentions that the knowledge base does not cover the issue and offer to open a support ticket for the user

---

# 📸 Demo

## APP DEMO (screenshots)

![App Screenshot](assets/project1.png)
![App Screenshot](assets/project2.png)
![App Screenshot](assets/project3.png)
![App Screenshot](assets/project4.png)
![App Screenshot](assets/project5.png)

---

# 📈 Results

**A working end-to-end assistant**: PDF knowledge base → retrieval → grounded answer with source citations → escalation to a human engineer.

**Multi-turn conversations work**: the assistant can ask a clarifying question and use the user's reply to find the right document.

**Support tickets** give engineers a structured summary (issue, environment, steps tried, priority, next steps) plus the full transcript.

The vector index is cached on disk, so restarts are fast and the embedding API is not called again unless the PDFs change.

---

# 🔮 Future Improvements

* Persistent sessions and tickets: store conversations in Redis or a database instead of server memory, so they survive restarts and multiple workers.

* Ticketing integration: send tickets to email, Jira or ServiceNow, and add ticket status tracking.

* Better retrieval: hybrid keyword and vector search, re-ranking, and an evaluation set of real questions to measure accuracy.

---

# 📚 About the Challenge

This project was developed as part of the [**Tips Hindawi**](https://www.tipshindawi.com/) **Challenge (June–July) 2026**.

[Tips Hindawi](https://www.tipshindawi.com/) is the internships department of [**Edrak for Ai**](https://edrak4ai.com/en), and the challenge encourages participants to build real-world projects, apply practical skills, and showcase their work through GitHub.

For more information about the challenge, training programs, and upcoming batches, visit the official [Tips Hindawi](https://www.tipshindawi.com/) website.

---

# 📄 License

This project is shared for educational and portfolio purposes.
