import { useState, useRef, useEffect, useCallback } from 'react'
import './App.css'

const API_BASE = import.meta.env.VITE_API_URL || '/api'

function App() {
  const [user, setUser] = useState(null)
  const [username, setUsername] = useState('')
  const [sessions, setSessions] = useState([])
  const [activeSessionId, setActiveSessionId] = useState(null)
  const [messages, setMessages] = useState([])
  const [inputValue, setInputValue] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [isConnected, setIsConnected] = useState(false)
  const messagesEndRef = useRef(null)
  const textareaRef = useRef(null)

  // Auto-scroll to bottom when messages change
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, isLoading])

  // Check backend health on mount
  useEffect(() => {
    const healthUrl = API_BASE.startsWith('http')
      ? `${API_BASE.replace(/\/api\/?$/, '')}/health`
      : '/health'
    fetch(healthUrl)
      .then(res => res.ok && setIsConnected(true))
      .catch(() => setIsConnected(false))
  }, [])

  // Auto-resize textarea
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = '24px'
      textareaRef.current.style.height = textareaRef.current.scrollHeight + 'px'
    }
  }, [inputValue])

  const fetchSessions = useCallback(async (userId) => {
    try {
      const res = await fetch(`${API_BASE}/chat/sessions`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ user_id: userId }),
      })
      if (!res.ok) return
      const data = await res.json()
      const loaded = data.map(s => ({
        id: s.session_id,
        title: s.title,
        createdAt: s.created_at,
        messageCount: s.message_count,
      }))
      setSessions(loaded)
      return loaded
    } catch (err) {
      console.error('Fetch sessions error:', err)
      return []
    }
  }, [])

  const loadSessionMessages = useCallback(async (userId, sessionId) => {
    try {
      const res = await fetch(`${API_BASE}/chat/history`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ user_id: userId, session_id: sessionId, limit: 100 }),
      })
      if (!res.ok) return
      const data = await res.json()
      setMessages(data)
    } catch (err) {
      console.error('Load messages error:', err)
      setMessages([])
    }
  }, [])

  const handleLogin = async (e) => {
    e.preventDefault()
    if (!username.trim()) return

    try {
      const res = await fetch(`${API_BASE}/user/login`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username: username.trim() }),
      })

      if (!res.ok) throw new Error('Login failed')
      const data = await res.json()
      setUser(data)

      // Load previous sessions from backend
      const prevSessions = await fetchSessions(data.user_id)
      if (prevSessions && prevSessions.length > 0) {
        // Open the most recent session
        setActiveSessionId(prevSessions[0].id)
        await loadSessionMessages(data.user_id, prevSessions[0].id)
      } else {
        // No previous sessions, start a new chat
        const sessionId = crypto.randomUUID()
        setSessions([{ id: sessionId, title: 'New conversation', createdAt: new Date().toISOString() }])
        setActiveSessionId(sessionId)
        setMessages([])
      }
    } catch (err) {
      console.error('Login error:', err)
    }
  }

  const startNewChat = useCallback(() => {
    const sessionId = crypto.randomUUID()
    const session = {
      id: sessionId,
      title: 'New conversation',
      createdAt: new Date().toISOString(),
    }
    setSessions(prev => [session, ...prev])
    setActiveSessionId(sessionId)
    setMessages([])
  }, [])

  const switchSession = async (sessionId) => {
    setActiveSessionId(sessionId)
    if (user) {
      await loadSessionMessages(user.user_id, sessionId)
    }
  }

  const sendMessage = async () => {
    if (!inputValue.trim() || isLoading || !user) return

    const userMessage = inputValue.trim()
    setInputValue('')
    setMessages(prev => [...prev, { role: 'user', content: userMessage }])
    setIsLoading(true)

    // Update session title from first message
    if (messages.length === 0) {
      setSessions(prev =>
        prev.map(s =>
          s.id === activeSessionId
            ? { ...s, title: userMessage.slice(0, 50) + (userMessage.length > 50 ? '...' : '') }
            : s
        )
      )
    }

    try {
      const res = await fetch(`${API_BASE}/chat/send`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          user_id: user.user_id,
          session_id: activeSessionId,
          message: userMessage,
        }),
      })

      if (!res.ok) throw new Error('Send failed')
      const data = await res.json()
      setMessages(prev => [...prev, { role: 'assistant', content: data.response }])
    } catch (err) {
      console.error('Send error:', err)
      setMessages(prev => [
        ...prev,
        { role: 'assistant', content: 'Sorry, I encountered an error. Please try again.' },
      ])
    } finally {
      setIsLoading(false)
    }
  }

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      sendMessage()
    }
  }

  const handleLogout = () => {
    setUser(null)
    setUsername('')
    setSessions([])
    setActiveSessionId(null)
    setMessages([])
  }

  // ── Login Screen ──
  if (!user) {
    return (
      <div className="login-screen">
        <div className="login-card">
          <div className="login-logo">
            <div className="login-logo-icon">🧠</div>
            <h1>MemoraeAI</h1>
            <p>AI that remembers what matters</p>
          </div>
          <form className="login-form" onSubmit={handleLogin}>
            <div className="login-input-group">
              <label htmlFor="username-input">Username</label>
              <input
                id="username-input"
                className="login-input"
                type="text"
                placeholder="Enter your username"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                autoFocus
                autoComplete="off"
              />
            </div>
            <button
              id="login-btn"
              className="login-btn"
              type="submit"
              disabled={!username.trim()}
            >
              Continue
            </button>
          </form>
        </div>
      </div>
    )
  }

  // ── Main Chat Interface ──
  return (
    <div className="app">
      {/* Sidebar */}
      <aside className="sidebar">
        <div className="sidebar-header">
          <div className="sidebar-logo">🧠</div>
          <span className="sidebar-title">MemoraeAI</span>
        </div>

        <div className="sidebar-actions">
          <button
            id="new-chat-btn"
            className="new-chat-btn"
            onClick={startNewChat}
          >
            <span>+</span> New conversation
          </button>
        </div>

        <div className="sidebar-sessions">
          {sessions.map((session) => (
            <div
              key={session.id}
              className={`session-item ${session.id === activeSessionId ? 'active' : ''}`}
              onClick={() => switchSession(session.id)}
            >
              {session.title}
            </div>
          ))}
        </div>

        <div className="sidebar-footer">
          <div className="user-info">
            <div className="user-avatar">
              {user.username[0].toUpperCase()}
            </div>
            <div className="user-details">
              <div className="user-name">{user.username}</div>
              <div className="user-status">● Online</div>
            </div>
            <button
              id="logout-btn"
              className="logout-btn"
              onClick={handleLogout}
              title="Logout"
            >
              ✕
            </button>
          </div>
        </div>
      </aside>

      {/* Main Chat Area */}
      <main className="main-area">
        <header className="chat-header">
          <span className="chat-header-title">
            {sessions.find(s => s.id === activeSessionId)?.title || 'New conversation'}
          </span>
          <span className="chat-header-badge">Memory-Enhanced</span>
          <div className="connection-status">
            <div className={`status-dot ${isConnected ? 'connected' : 'disconnected'}`} />
            <span>{isConnected ? 'Connected' : 'Offline'}</span>
          </div>
        </header>

        <div className="messages-area">
          {messages.length === 0 && !isLoading ? (
            <div className="messages-empty">
              <div className="messages-empty-icon">💭</div>
              <h2>Start a conversation</h2>
              <p>
                I'm an AI assistant with persistent memory. I remember your
                preferences, facts, and goals across conversations. Try telling
                me something about yourself!
              </p>
            </div>
          ) : (
            messages.map((msg, i) => (
              <div key={i} className={`message ${msg.role}`}>
                <div className="message-avatar">
                  {msg.role === 'user'
                    ? user.username[0].toUpperCase()
                    : '✦'}
                </div>
                <div className="message-content">{msg.content}</div>
              </div>
            ))
          )}

          {isLoading && (
            <div className="typing-indicator">
              <div className="message-avatar" style={{
                background: 'var(--bg-tertiary)',
                border: '1px solid var(--border-medium)',
                color: 'var(--text-accent)',
                width: '28px',
                height: '28px',
                borderRadius: '50%',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                fontSize: '0.75rem',
              }}>✦</div>
              <div className="typing-dots">
                <div className="typing-dot" />
                <div className="typing-dot" />
                <div className="typing-dot" />
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        <div className="chat-input-area">
          <div className="chat-input-container">
            <textarea
              id="chat-input"
              className="chat-textarea"
              ref={textareaRef}
              placeholder="Type a message..."
              value={inputValue}
              onChange={(e) => setInputValue(e.target.value)}
              onKeyDown={handleKeyDown}
              rows={1}
              disabled={isLoading}
            />
            <button
              id="send-btn"
              className="send-btn"
              onClick={sendMessage}
              disabled={!inputValue.trim() || isLoading}
              title="Send message"
            >
              ↑
            </button>
          </div>
          <div className="chat-input-hint">
            Press Enter to send, Shift+Enter for new line
          </div>
        </div>
      </main>
    </div>
  )
}

export default App
