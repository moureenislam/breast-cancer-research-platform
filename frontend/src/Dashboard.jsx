import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, Banner, dayOf, Heading, messageOf, OUTCOMES, OutcomeTag, pct } from "./shared";
import { PredictionTable } from "./History";

function OutcomeBars({ rows }) {
  const total = rows.reduce((sum, r) => sum + r.count, 0);
  return (
    <div className="outcome-bars">
      {rows.map((r) => (
        <Link to={`/history?outcome=${r.outcome}`} key={r.outcome} title={`${r.count} of ${total} images`}>
          <span>{OUTCOMES[r.outcome].label}</span>
          <div>
            <i style={{ width: `${(r.count / total) * 100}%`, background: OUTCOMES[r.outcome].color }} />
          </div>
          <b>{r.count}</b>
        </Link>
      ))}
    </div>
  );
}

function ExpertAgreement({ reviews }) {
  const total = reviews.reduce((s, r) => s + r.count, 0);
  if (!total)
    return (
      <div className="empty">No expert opinions yet. Open a result and use “Expert opinion” to add one.</div>
    );
  const labels = ["malignant", "benign", "normal", "unsure"];
  const at = (o, l) => reviews.find((r) => r.outcome === o && r.review_label === l)?.count || 0;
  return (
    <table>
      <thead>
        <tr>
          <th>AI result</th>
          {labels.map((l) => (
            <th key={l}>Expert: {l}</th>
          ))}
        </tr>
      </thead>
      <tbody>
        {Object.keys(OUTCOMES)
          .filter((o) => reviews.some((r) => r.outcome === o))
          .map((o) => (
            <tr key={o}>
              <td>
                <OutcomeTag outcome={o} />
              </td>
              {labels.map((l) => (
                <td key={l}>{at(o, l)}</td>
              ))}
            </tr>
          ))}
      </tbody>
    </table>
  );
}

export default function Dashboard() {
  const [d, D] = useState(null),
    [error, E] = useState("");
  useEffect(() => {
    api
      .get("/dashboard/summary")
      .then((r) => D(r.data))
      .catch((x) => E(messageOf(x)));
  }, []);
  if (error)
    return (
      <>
        <Heading eyebrow="WORKSPACE / OVERVIEW" title="Research dashboard" />
        <Banner tone="error">{error}</Banner>
      </>
    );
  if (!d) return <p className="page-loading">Loading live dashboard…</p>;
  const count = (o) => d.outcomes.find((x) => x.outcome === o)?.count || 0;
  const present = Object.keys(OUTCOMES).filter((o) => d.activity.some((day) => day[o]));
  return (
    <>
      <Heading
        eyebrow="WORKSPACE / OVERVIEW"
        title="Research dashboard"
        action={
          <Link className="primary linkbtn" to="/analysis/new">
            Analyse images
          </Link>
        }
      >
        Live totals from your records. Each image counts once, with its newest result.
      </Heading>
      {count("malignant") + count("possible_malignant") > 0 && d.waiting_for_review > 0 && (
        <Banner tone="error">
          {d.waiting_for_review} {d.waiting_for_review === 1 ? "result is" : "results are"} waiting for an expert
          opinion. Malignant and possible malignant results are listed first below.
        </Banner>
      )}
      <div className="cards">
        {[
          ["Malignant", count("malignant"), "images", "malignant"],
          ["Possible malignant", count("possible_malignant"), "at least one model says malignant", "possible_malignant"],
          ["Inconclusive", count("inconclusive"), "no clear answer", "inconclusive"],
          ["Benign or normal", count("benign") + count("normal"), "no model says malignant", "benign"],
        ].map(([name, value, note, key]) => (
          <div className="card marked" key={name} style={{ borderTopColor: OUTCOMES[key].color }}>
            <span>{name}</span>
            <strong>{value}</strong>
            <small>{note}</small>
          </div>
        ))}
      </div>
      <div className="cards">
        {[
          ["Patients", d.patients, "records"],
          ["AI analyses", d.analyses, `of ${d.images_analysed} images`],
          ["Waiting for review", d.waiting_for_review, "without an expert opinion"],
          [
            "Average time",
            d.average_processing_ms == null ? "—" : `${(d.average_processing_ms / 1000).toFixed(1)} s`,
            "per image",
          ],
        ].map(([name, value, note]) => (
          <div className="card" key={name}>
            <span>{name}</span>
            <strong>{value}</strong>
            <small>{note}</small>
          </div>
        ))}
      </div>
      <section className="panel">
        <h2>Needs an expert</h2>
        {d.worklist.length ? (
          <table>
            <thead>
              <tr>
                <th>Result</th>
                <th>Patient</th>
                <th>Scan date</th>
                <th>Chance of malignant</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {d.worklist.map((x) => (
                <tr key={x.id}>
                  <td>
                    <OutcomeTag outcome={x.outcome} />
                  </td>
                  <td>{x.patient_code}</td>
                  <td>{dayOf(x.scan_date)}</td>
                  <td>{x.malignant_chance == null ? "—" : pct(x.malignant_chance, 0)}</td>
                  <td>
                    <Link to={`/analysis/${x.id}`}>Review</Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <div className="empty">Nothing is waiting for review.</div>
        )}
      </section>
      <div className="chart-grid">
        <section className="panel">
          <h2>Results</h2>
          {d.outcomes.length ? <OutcomeBars rows={d.outcomes} /> : <div className="empty">No analysis data available yet.</div>}
        </section>
        <section className="panel">
          <h2>Images analysed per day</h2>
          {d.activity.length ? (
            <div className="chart">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={d.activity} maxBarSize={24}>
                  <CartesianGrid vertical={false} stroke="#e6ebe8" />
                  <XAxis dataKey="day" tickLine={false} axisLine={{ stroke: "#d5ddd9" }} fontSize={12} />
                  <YAxis allowDecimals={false} tickLine={false} axisLine={false} width={28} fontSize={12} />
                  <Tooltip cursor={{ fill: "#f1f5f3" }} />
                  <Legend formatter={(v) => <span className="legend-text">{v}</span>} />
                  {present.map((o) => (
                    <Bar
                      key={o}
                      dataKey={o}
                      name={OUTCOMES[o].short || OUTCOMES[o].label}
                      stackId="day"
                      fill={OUTCOMES[o].color}
                      stroke="#fff"
                      strokeWidth={2}
                      isAnimationActive={false}
                    />
                  ))}
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="empty">No analysis data available yet.</div>
          )}
        </section>
      </div>
      <div className="chart-grid">
        <section className="panel">
          <h2>Compare over time</h2>
          {d.follow_up.length ? (
            <table>
              <tbody>
                {d.follow_up.map((p) => (
                  <tr key={p.patient_id}>
                    <td>{p.patient_code}</td>
                    <td>{p.scans} analysed images</td>
                    <td>
                      <Link to={`/patients/${p.patient_id}/compare`}>Compare</Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <div className="empty">Patients with two or more analysed images appear here.</div>
          )}
        </section>
        <section className="panel">
          <h2>AI result and expert opinion</h2>
          <ExpertAgreement reviews={d.reviews} />
        </section>
      </div>
      <section className="panel">
        <div className="panel-title">
          <h2>Recent analyses</h2>
          <Link to="/history">View history</Link>
        </div>
        {d.recent_analyses.length ? (
          <PredictionTable rows={d.recent_analyses} />
        ) : (
          <div className="empty">
            No analyses yet. <Link to="/patients/new">Add a patient</Link>, then upload an image.
          </div>
        )}
      </section>
    </>
  );
}
