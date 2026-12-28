import React, { useEffect, useRef, useState } from "react";
import { api, Banner, ClassTag, messageOf } from "./shared";

const EVIDENCE = {
  whole_image: "The whole image",
  lesion_found: "How clearly a lesion was found",
  lesion_inside: "Inside the lesion",
  surrounding_ring: "Tissue around the lesion",
  starting_point: "Starting point (same for every image)",
};

// Our own model adds up separate scores. This shows exactly the numbers it added.
export function EvidencePanel({ details }) {
  const { evidence, lesion } = details;
  if (!evidence) return null;
  const classes = Object.keys(evidence.starting_point);
  const total = Object.fromEntries(classes.map((c) => [c, Object.values(evidence).reduce((s, v) => s + v[c], 0)]));
  const widest = Math.max(...Object.values(evidence).flatMap((v) => classes.map((c) => Math.abs(v[c]))), 0.01);
  const signed = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(2)}`;
  return (
    <section className="panel">
      <h2>How our own model added up its answer</h2>
      <p className="muted">
        This model was designed for this project. It scores each part separately and adds the scores, so these numbers are
        the calculation itself and not a guess made afterwards. A bar to the right speaks for the class, a bar to the
        left against it. The highest total wins.
      </p>
      <table className="evidence">
        <thead>
          <tr>
            <th>Evidence</th>
            {classes.map((c) => (
              <th key={c}>
                <ClassTag name={c} />
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {Object.entries(EVIDENCE).map(([key, label]) => (
            <tr key={key}>
              <td>{label}</td>
              {classes.map((c) => {
                const v = evidence[key][c];
                const size = (Math.abs(v) / widest) * 50;
                return (
                  <td key={c}>
                    <span className="signed-bar" aria-hidden="true">
                      <i className={v >= 0 ? "for" : "against"} style={{ width: `${size}%` }} />
                    </span>
                    {signed(v)}
                  </td>
                );
              })}
            </tr>
          ))}
          <tr className="total">
            <td>Total</td>
            {classes.map((c) => (
              <td key={c}>{signed(total[c])}</td>
            ))}
          </tr>
        </tbody>
      </table>
      <p>
        {lesion
          ? `It outlined an area of ${(lesion.area_fraction * 100).toFixed(1)}% of the image, ${lesion.width_px} × ${lesion.height_px} pixels (width ÷ height = ${lesion.width_to_height}). See “Outline by our own model” above. It sometimes draws an outline where there is no lesion.`
          : "It did not outline any lesion in this image."}
      </p>
    </section>
  );
}

export function ReviewPanel({ prediction, onSaved }) {
  const [label, L] = useState(prediction.review_label || ""),
    [note, N] = useState(prediction.review_note || ""),
    [message, M] = useState(null);
  async function save(e) {
    e.preventDefault();
    try {
      const r = await api.put(`/predictions/${prediction.id}/review`, { label: label || null, note });
      onSaved(r.data);
      M(["info", label ? "Expert opinion saved." : "Expert opinion removed."]);
    } catch (x) {
      M(["error", messageOf(x)]);
    }
  }
  return (
    <section className="panel">
      <h2>Expert opinion</h2>
      <p className="muted">
        For a radiologist or doctor who has checked this image. It is saved next to the AI result and never changes it.
      </p>
      <form className="form" onSubmit={save}>
        <label>
          Opinion
          <select value={label} onChange={(e) => L(e.target.value)}>
            <option value="">No opinion yet</option>
            <option value="malignant">Malignant</option>
            <option value="benign">Benign</option>
            <option value="normal">Normal</option>
            <option value="unsure">Unsure</option>
          </select>
        </label>
        <label>
          Expert note (optional)
          <input maxLength="2000" value={note} onChange={(e) => N(e.target.value)} />
        </label>
        <div className="wide actions">
          <button className="secondary">Save opinion</button>
          {prediction.reviewed_at && (
            <span className="muted">Last saved {new Date(prediction.reviewed_at).toLocaleString()}</span>
          )}
        </div>
      </form>
      {message && <Banner tone={message[0]}>{message[1]}</Banner>}
    </section>
  );
}

const SUGGESTIONS = [
  "Why did the AI give this result?",
  "Why not another class?",
  "How sure is this result?",
  "What should happen next?",
];

export function AskPanel({ prediction }) {
  const [turns, T] = useState([]),
    [question, Q] = useState(""),
    [busy, B] = useState(false),
    [error, E] = useState("");
  const log = useRef(null);
  useEffect(() => {
    if (log.current) log.current.scrollTop = log.current.scrollHeight;
  }, [turns, busy]);
  async function ask(text) {
    const q = text.trim();
    if (!q || busy) return;
    B(true);
    E("");
    Q("");
    const history = turns.map(({ role, content }) => ({ role, content })).slice(-6);
    T((old) => [...old, { role: "user", content: q }]);
    try {
      const r = (await api.post(`/predictions/${prediction.id}/chat`, { question: q, history })).data;
      T((old) => [...old, { role: "assistant", content: r.answer, notice: r.notice, sources: r.sources }]);
    } catch (x) {
      T((old) => old.slice(0, -1));
      Q(q);
      E(messageOf(x));
    } finally {
      B(false);
    }
  }
  return (
    <section className="panel ask">
      <h2>Ask about this result</h2>
      <p className="muted">
        A small language model on this computer answers from the saved result and the project notes. It has not seen the
        image and it can make mistakes. Ask in English for the best answers. Nothing is sent to the internet, and the chat is not saved.
      </p>
      {turns.length > 0 && (
        <div className="chat" ref={log} aria-live="polite">
          {turns.map((t, i) => (
            <div key={i} className={t.role}>
              <p>{t.content}</p>
              {t.notice && <small>{t.notice}</small>}
              {t.sources?.length > 0 && <small>Project notes used: {t.sources.join("; ")}</small>}
            </div>
          ))}
          {busy && <div className="assistant">Thinking…</div>}
        </div>
      )}
      <div className="tabs">
        {SUGGESTIONS.map((s) => (
          <button key={s} type="button" disabled={busy} onClick={() => ask(s)}>
            {s}
          </button>
        ))}
      </div>
      {error && <Banner tone="error">{error}</Banner>}
      <form
        className="ask-form"
        onSubmit={(e) => {
          e.preventDefault();
          ask(question);
        }}
      >
        <input
          aria-label="Your question"
          maxLength="500"
          placeholder="Type a question about this result"
          value={question}
          onChange={(e) => Q(e.target.value)}
        />
        <button className="primary" disabled={busy || !question.trim()}>
          Ask
        </button>
      </form>
    </section>
  );
}
