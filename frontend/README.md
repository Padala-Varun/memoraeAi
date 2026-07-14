# MemoraeAI — Frontend

React chat interface for MemoraeAI with persistent session management.

## Tech Stack

- **React 19** with Vite
- **Vanilla CSS** — Premium dark theme with glassmorphism
- **No heavy dependencies** — Lightweight, fast

## Features

- 🔐 Username-based login
- 💬 Real-time chat with memory-augmented AI responses
- 📂 Persistent session sidebar (sessions survive login/logout)
- ✨ Typing indicator with smooth animations
- 🎨 Premium dark theme with responsive layout

## Development

```bash
npm install
npm run dev
```

Runs on `http://localhost:5173` with API proxy to `http://127.0.0.1:8000`.

## Build

```bash
npm run build
npm run preview
```

## Project Structure

```
src/
├── main.jsx       # React entry point
├── App.jsx        # Full chat UI (login, sidebar, messages, input)
├── App.css        # Component styles
└── index.css      # Design system (colors, typography, animations)
```

See the [root README](../README.md) for full project documentation.
