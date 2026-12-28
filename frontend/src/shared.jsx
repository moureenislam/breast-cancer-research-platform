import React, { useEffect, useState } from "react";
import axios from "axios";

export const api = axios.create({ baseURL: import.meta.env.VITE_API_URL || "http://127.0.0.1:8000/api" });
let activeToken = null;
export const getToken = () => activeToken;
export const setToken = (token) => {
  activeToken = token;
};
api.interceptors.request.use((c) => {
  if (activeToken) c.headers.Authorization = `Bearer ${activeToken}`;
  return c;
});
api.interceptors.response.use(
  (r) => r,
  (e) => {
    if (e.response?.status === 401) {
      activeToken = null;
      window.dispatchEvent(new Event("auth-expired"));
    }
    return Promise.reject(e);
  },
);

export function messageOf(err) {
  const d = err?.response?.data?.detail;
  return typeof d === "string"
    ? d
    : d?.message || JSON.stringify(d) || "Request failed. Check the API and try again.";
}
export function Banner({ children, tone = "info" }) {
  return (
    <div className={`banner ${tone}`} role="status">
      {children}
    </div>
  );
}

export function Heading({ eyebrow, title, children, action }) {
  return (
    <div className="heading">
      <div>
        <div className="eyebrow">{eyebrow}</div>
        <h1>{title}</h1>
        {children && <p>{children}</p>}
      </div>
      {action}
    </div>
  );
}

export async function download(path, name) {
  const r = await api.get(path, { responseType: "blob" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(r.data);
  a.download = name;
  a.click();
  URL.revokeObjectURL(a.href);
}

// Images are private: fetch them with the bearer token and show them as object URLs.
export function ProtectedImage({ path, alt }) {
  const [src, S] = useState(null),
    [error, E] = useState("");
  useEffect(() => {
    let live = true;
    let objectUrl = null;
    api
      .get(path, { responseType: "blob" })
      .then((r) => {
        objectUrl = URL.createObjectURL(r.data);
        if (live) S(objectUrl);
      })
      .catch(() => live && E("Image unavailable."));
    return () => {
      live = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [path]);
  return src ? (
    <img className="explanation" src={src} alt={alt} />
  ) : (
    <div className="empty">{error || "Loading image…"}</div>
  );
}

export const CLASS_COLORS = { normal: "#1baf7a", benign: "#2a78d6", malignant: "#d03b3b" };
export const METHOD_NAMES = { gradcam: "Grad-CAM", "gradcam++": "Grad-CAM++" };
export const pct = (v, digits = 1) => `${(v * 100).toFixed(digits)}%`;
export const chanceOf = (p) => p.probabilities?.[p.predicted_class];
export function ClassTag({ name }) {
  return (
    <span className="class-tag">
      <i className="swatch" style={{ background: CLASS_COLORS[name] || "#666" }} />
      {name}
    </span>
  );
}

export function MetricTable({ rows, head }) {
  return (
    <table>
      <thead>
        <tr>
          {head.map((h) => (
            <th key={h}>{h}</th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r[0]}>
            {r.map((c, i) => (
              <td key={i}>{c}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

// The one status shown for an analysis on every page. Order = most urgent first.
export const OUTCOMES = {
  malignant: { label: "Malignant", color: "#d03b3b" },
  possible_malignant: { label: "Inconclusive – possible malignant", short: "Possible malignant", color: "#eda100" },
  inconclusive: { label: "Inconclusive", color: "#4a3aa7" },
  benign: { label: "Benign", color: "#2a78d6" },
  normal: { label: "Normal", color: "#1baf7a" },
};
export function OutcomeTag({ outcome, large }) {
  const o = OUTCOMES[outcome] || { label: outcome, color: "#666" };
  return (
    <span className={`outcome outcome-${outcome}${large ? " large" : ""}`}>
      <i className="swatch" style={{ background: o.color }} />
      {o.label}
    </span>
  );
}
export const dayOf = (iso) => new Date(`${iso}T00:00:00`).toLocaleDateString();
