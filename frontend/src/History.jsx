import React, { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, Banner, dayOf, download, Heading, messageOf, OUTCOMES, OutcomeTag, pct } from "./shared";

export function PredictionTable({ rows }) {
  return (
    <table>
      <thead>
        <tr>
          <th>Analysis</th>
          <th>Patient</th>
          <th>Scan date</th>
          <th>Result</th>
          <th>Votes</th>
          <th>Chance of malignant</th>
          <th>Expert</th>
          <th></th>
        </tr>
      </thead>
      <tbody>
        {rows.map((p) => (
          <tr key={p.id}>
            <td>#{p.id}</td>
            <td>{p.patient_code}</td>
            <td>{dayOf(p.scan_date)}</td>
            <td>
              <OutcomeTag outcome={p.outcome} />
            </td>
            <td>{p.models_total ? `${p.votes_for_result} of ${p.models_total} ${p.predicted_class}` : "—"}</td>
            <td>{p.malignant_chance == null ? "—" : pct(p.malignant_chance)}</td>
            <td>{p.review_label || "—"}</td>
            <td>
              <Link to={`/analysis/${p.id}`}>View</Link>
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

// Chance of malignant for each scan date of one patient; newest analysis of every image.
export function Timeline({ rows, limit = 0.7 }) {
  const newest = Object.values(
    rows.reduce((all, r) => (all[r.study_id]?.id > r.id ? all : { ...all, [r.study_id]: r }), {}),
  ).filter((r) => r.malignant_chance != null);
  if (newest.length < 2) return null;
  const data = newest
    .sort((a, b) => a.scan_date.localeCompare(b.scan_date) || a.id - b.id)
    .map((r) => ({ ...r, label: `${dayOf(r.scan_date)} (#${r.id})`, value: r.malignant_chance * 100 }));
  return (
    <div className="chart">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 12, right: 30, bottom: 4, left: 0 }}>
          <CartesianGrid vertical={false} stroke="#e6ebe8" />
          <XAxis dataKey="label" tickLine={false} axisLine={{ stroke: "#d5ddd9" }} fontSize={12} />
          <YAxis domain={[0, 100]} unit="%" tickLine={false} axisLine={false} width={44} fontSize={12} />
          <ReferenceLine
            y={limit * 100}
            stroke="#61756c"
            strokeWidth={1.5}
            strokeDasharray="6 4"
            label={{ value: `limit ${limit * 100}%`, position: "insideTopRight", fontSize: 12, fill: "#61756c" }}
          />
          <Tooltip
            formatter={(v, _n, item) => [`${v.toFixed(1)}%`, `Chance of malignant (${OUTCOMES[item.payload.outcome].label})`]}
          />
          <Line
            dataKey="value"
            stroke="#d03b3b"
            strokeWidth={2}
            dot={{ r: 5, fill: "#d03b3b", stroke: "#fff", strokeWidth: 2 }}
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export function PredictionHistory() {
  const [params, setParams] = useSearchParams(),
    outcome = params.get("outcome") || "",
    [rows, R] = useState([]),
    [q, Q] = useState(""),
    [err, E] = useState("");
  useEffect(() => {
    let live = true;
    api
      .get("/predictions", { params: { q: q || undefined, outcome: outcome || undefined, limit: 100 } })
      .then((r) => live && R(r.data))
      .catch((x) => live && E(messageOf(x)));
    return () => {
      live = false;
    };
  }, [q, outcome]);
  return (
    <>
      <Heading
        eyebrow="WORKSPACE / HISTORY"
        title="Prediction history"
        action={
          <button
            className="secondary"
            onClick={() => download("/predictions/export.csv", "analyses.csv").catch((x) => E(messageOf(x)))}
          >
            Export as CSV
          </button>
        }
      >
        Saved results of all analyses, newest first.
      </Heading>
      <section className="panel">
        <div className="toolbar">
          <input placeholder="Filter by patient code" value={q} onChange={(e) => Q(e.target.value)} />
          <select
            aria-label="Filter by result"
            value={outcome}
            onChange={(e) => setParams(e.target.value ? { outcome: e.target.value } : {})}
          >
            <option value="">All results</option>
            {Object.entries(OUTCOMES).map(([k, o]) => (
              <option key={k} value={k}>
                {o.label}
              </option>
            ))}
          </select>
        </div>
        {err && <Banner tone="error">{err}</Banner>}
        {rows.length ? <PredictionTable rows={rows} /> : <div className="empty">No analyses found.</div>}
        {rows.length === 100 && <p className="muted">The newest 100 are shown. The CSV file contains all of them.</p>}
      </section>
    </>
  );
}
