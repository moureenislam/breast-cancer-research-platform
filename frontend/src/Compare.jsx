import React, { useEffect, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";
import { api, Banner, ClassTag, dayOf, Heading, messageOf, MetricTable, OutcomeTag, pct, ProtectedImage } from "./shared";
import { Timeline } from "./History";

const VIEWS = [
  ["image", "Uploaded images"],
  ["combined", "Heatmaps"],
  ["outline", "Most important area"],
  ["lesion", "Outline by our own model"],
];

export default function Compare() {
  const { id } = useParams(),
    [params, setParams] = useSearchParams(),
    [history, H] = useState(null),
    [d, D] = useState(null),
    [view, V] = useState("image"),
    [err, E] = useState("");
  const first = params.get("first"),
    second = params.get("second");
  useEffect(() => {
    api
      .get(`/patients/${id}/history`)
      .then((r) => {
        H(r.data);
        if (first && second) return;
        // Start with the oldest and the newest scan: newest analysis of each image, ordered by scan date.
        const newest = {};
        for (const { summary: s } of r.data.predictions) if (!(newest[s.study_id]?.id > s.id)) newest[s.study_id] = s;
        const ordered = Object.values(newest).sort((a, b) => a.scan_date.localeCompare(b.scan_date) || a.id - b.id);
        if (ordered.length > 1) setParams({ first: ordered[0].id, second: ordered.at(-1).id }, { replace: true });
      })
      .catch((x) => E(messageOf(x)));
  }, [id]);
  useEffect(() => {
    if (!first || !second) return;
    let live = true;
    E("");
    api
      .get(`/patients/${id}/comparison`, { params: { first, second } })
      .then((r) => live && D(r.data))
      .catch((x) => {
        if (!live) return;
        D(null);
        E(messageOf(x));
      });
    return () => {
      live = false;
    };
  }, [id, first, second]);
  if (!history && !err) return <p className="page-loading">Loading…</p>;
  const rows = (history?.predictions || []).map((x) => x.summary);
  const pick = (key, value) => setParams({ first, second, [key]: value });
  const select = (key, label, value) => (
    <label>
      {label}
      <select value={value || ""} onChange={(e) => pick(key, e.target.value)}>
        {rows.map((r) => (
          <option key={r.id} value={r.id}>
            {dayOf(r.scan_date)} · {r.original_filename} · analysis #{r.id}
          </option>
        ))}
      </select>
    </label>
  );
  const available = d
    ? VIEWS.filter(
        ([k]) =>
          k === "image" ||
          [d.earlier, d.later].every(({ prediction: p }) =>
            k === "combined" ? p.explanation_key : k === "outline" ? p.details?.outline_key : p.details?.lesion_key,
          ),
      )
    : [];
  const shown = available.some(([k]) => k === view) ? view : "image";
  return (
    <>
      <Heading
        eyebrow="WORKSPACE / PATIENTS / COMPARISON"
        title={history ? `Compare scans of ${history.patient.patient_code}` : "Compare scans"}
        action={<Link to={`/patients/${id}`}>Back to the patient</Link>}
      >
        Put an earlier scan next to a later one.
      </Heading>
      {err && <Banner tone="error">{err}</Banner>}
      {rows.length < 2 ? (
        <section className="panel">
          <div className="empty">
            This patient needs at least two analyses.{" "}
            <Link to={`/analysis/new?patient=${id}`}>Upload another image</Link>
          </div>
        </section>
      ) : (
        <section className="panel form">
          {select("first", "One scan", first)}
          {select("second", "Other scan", second)}
        </section>
      )}
      {d && (
        <>
          <section className="panel">
            <h2>What changed</h2>
            <ul className="reasons">
              {d.summary.map((line) => (
                <li key={line}>{line}</li>
              ))}
            </ul>
            <div className="cautions">
              <b>Read this with care</b>
              <ul>
                {d.cautions.map((line) => (
                  <li key={line}>{line}</li>
                ))}
              </ul>
            </div>
          </section>
          <section className="panel">
            <h2>Side by side</h2>
            <div className="tabs" role="group" aria-label="Picture type">
              {available.map(([k, label]) => (
                <button key={k} aria-pressed={shown === k} onClick={() => V(k)}>
                  {label}
                </button>
              ))}
            </div>
            <div className="xai-grid">
              {[
                ["Earlier", d.earlier],
                ["Later", d.later],
              ].map(([name, x]) => (
                <figure key={name}>
                  <h3>
                    {name}: {dayOf(x.summary.scan_date)}
                    {x.study.breast_side ? `, ${x.study.breast_side} breast` : ""}
                  </h3>
                  <p>
                    <OutcomeTag outcome={x.summary.outcome} large />
                  </p>
                  <ProtectedImage
                    path={
                      shown === "image"
                        ? `/studies/${x.study.id}/image`
                        : `/predictions/${x.prediction.id}/explanation?view=${shown}`
                    }
                    alt={`${name} scan`}
                  />
                  <figcaption>
                    {x.study.original_filename} · <Link to={`/analysis/${x.prediction.id}`}>Open the full result</Link>
                  </figcaption>
                </figure>
              ))}
            </div>
          </section>
          <section className="panel">
            <h2>Chance of each class</h2>
            <MetricTable
              head={["Class", "Earlier", "Later", "Change"]}
              rows={d.chances.map((c) => [
                <ClassTag name={c.class} />,
                pct(c.earlier),
                pct(c.later),
                `${c.change >= 0 ? "+" : "−"}${Math.abs(c.change * 100).toFixed(1)} points`,
              ])}
            />
            <h3>Chance of malignant over time</h3>
            <Timeline rows={rows} limit={d.later.prediction.details?.decision_limit} />
          </section>
        </>
      )}
    </>
  );
}
