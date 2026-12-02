import { useEffect, useState } from "react";
import "./App.css";

const API_BASE_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";
const MAX_CHARS = 1000;

const SAMPLE_MESSAGES = [
  {
    label: "Spam: Cash Prize",
    text: "URGENT! You have won a FREE 1000 cash prize! Call 09061701461 now to claim.",
  },
  {
    label: "Spam: Account Alert",
    text: "CONGRATULATIONS! Your mobile number was selected for a £500 gift voucher. Reply CLAIM to 80085.",
  },
  {
    label: "Ham: Lunch Plans",
    text: "Hey, are we still meeting for lunch at 12:30 today?",
  },
  {
    label: "Ham: Running Late",
    text: "Stuck in traffic on the way home, should be there in about 15 minutes.",
  },
];

export default function App() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [apiStatus, setApiStatus] = useState("checking");

  useEffect(() => {
    let active = true;
    async function checkHealth() {
      try {
        const res = await fetch(`${API_BASE_URL}/health`);
        if (!res.ok) throw new Error("Unhealthy");
        const data = await res.json();
        if (active) {
          setApiStatus(data.model_loaded ? "online" : "degraded");
        }
      } catch {
        if (active) setApiStatus("offline");
      }
    }
    checkHealth();
    return () => {
      active = false;
    };
  }, []);

  const trimmedLength = text.trim().length;
  const isTooLong = text.length > MAX_CHARS;
  const canSubmit = trimmedLength > 0 && !isTooLong && !loading;

  async function handleAnalyze(event) {
    event?.preventDefault();
    if (!canSubmit) return;

    setLoading(true);
    setError("");

    try {
      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });

      const data = await response.json();
      if (!response.ok) {
        const detail =
          Array.isArray(data?.detail) && data.detail[0]?.msg
            ? data.detail[0].msg
            : data?.detail || "Prediction request failed.";
        throw new Error(detail);
      }

      const entry = {
        id: Date.now(),
        text: text.trim(),
        spam: data.spam,
        probability: data.probability,
      };
      setResult(entry);
      setHistory((prev) => [entry, ...prev].slice(0, 5));
      setApiStatus("online");
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Could not reach the FastAPI backend. Ensure uvicorn is running on port 8000."
      );
    } finally {
      setLoading(false);
    }
  }

  function handleKeyDown(event) {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      handleAnalyze();
    }
  }

  const spamPct = result ? Math.round(result.probability * 1000) / 10 : 0;

  return (
    <main className="page">
      <section className="card">
        <header className="header">
          <div>
            <p className="eyebrow">TF-IDF + Calibrated Linear SVM</p>
            <h1>SMS Spam Detector</h1>
          </div>
          <span className={`status-pill status-${apiStatus}`}>
            <span className="dot" />
            {apiStatus === "online"
              ? "API Online"
              : apiStatus === "checking"
                ? "Checking API..."
                : apiStatus === "degraded"
                  ? "Model Not Loaded"
                  : "API Offline"}
          </span>
        </header>

        <p className="subtitle">
          Paste any SMS message below to classify it as <strong>Spam</strong> or{" "}
          <strong>Ham (Not Spam)</strong> with a calibrated probability score.
        </p>

        <div className="samples">
          <span className="samples-label">Try an example:</span>
          <div className="sample-buttons">
            {SAMPLE_MESSAGES.map((sample) => (
              <button
                key={sample.label}
                type="button"
                className="chip"
                onClick={() => {
                  setText(sample.text);
                  setError("");
                }}
              >
                {sample.label}
              </button>
            ))}
          </div>
        </div>

        <form onSubmit={handleAnalyze} className="form">
          <label htmlFor="sms-input" className="sr-only">
            SMS Message
          </label>
          <textarea
            id="sms-input"
            rows={4}
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Enter an SMS message (e.g., 'Hey, are we still on for dinner tonight?')..."
          />

          <div className="form-footer">
            <span className={`char-count ${isTooLong ? "char-over" : ""}`}>
              {text.length} / {MAX_CHARS} chars
            </span>
            <div className="actions">
              {text && (
                <button
                  type="button"
                  className="btn-secondary"
                  onClick={() => {
                    setText("");
                    setResult(null);
                    setError("");
                  }}
                >
                  Clear
                </button>
              )}
              <button type="submit" className="btn-primary" disabled={!canSubmit}>
                {loading ? "Analyzing..." : "Analyze Message"}
              </button>
            </div>
          </div>
        </form>

        {error && (
          <div className="alert-error" role="alert">
            {error}
          </div>
        )}

        {result && (
          <div className={`result-card ${result.spam ? "is-spam" : "is-ham"}`}>
            <div className="result-top">
              <div>
                <span className="result-label">Prediction</span>
                <h2>{result.spam ? "SPAM" : "HAM (Not Spam)"}</h2>
              </div>
              <div className="result-prob">
                <span className="result-label">Spam Probability</span>
                <strong>{spamPct.toFixed(1)}%</strong>
              </div>
            </div>
            <div className="progress-track" aria-hidden="true">
              <div
                className="progress-fill"
                style={{ width: `${Math.min(100, Math.max(0, spamPct))}%` }}
              />
            </div>
          </div>
        )}

        {history.length > 0 && (
          <div className="history">
            <h3>Recent Checks</h3>
            <ul>
              {history.map((item) => (
                <li key={item.id}>
                  <span className={`badge ${item.spam ? "badge-spam" : "badge-ham"}`}>
                    {item.spam ? "SPAM" : "HAM"}
                  </span>
                  <span className="history-text">{item.text}</span>
                  <span className="history-prob">
                    {(item.probability * 100).toFixed(1)}%
                  </span>
                </li>
              ))}
            </ul>
          </div>
        )}
      </section>
    </main>
  );
}
