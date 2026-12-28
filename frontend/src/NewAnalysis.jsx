import React, { useEffect, useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, Banner, Heading, messageOf, OutcomeTag } from "./shared";

const MAX_FILES = 20;
const today = () => {
  const d = new Date();
  return new Date(d.getTime() - d.getTimezoneOffset() * 60000).toISOString().slice(0, 10);
};

export default function NewAnalysis() {
  const nav = useNavigate(),
    [patients, P] = useState([]),
    [patient, I] = useState(new URLSearchParams(location.search).get("patient") || ""),
    [items, F] = useState([]),
    [error, E] = useState(""),
    [phase, S] = useState("choose"); // choose -> working -> done
  // Redirect after an upload only if the user is still on this page.
  const mounted = useRef(false);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);
  useEffect(() => {
    api
      .get("/patients", { params: { limit: 100 } })
      .then((r) => P(r.data.items))
      .catch((x) => E(messageOf(x)));
  }, []);
  const set = (i, patch) => F((old) => old.map((x, j) => (j === i ? { ...x, ...patch } : x)));
  function choose(list) {
    const files = [...list];
    E(files.length > MAX_FILES ? `Please choose at most ${MAX_FILES} files at once.` : "");
    S("choose");
    F(
      files
        .slice(0, MAX_FILES)
        .map((file) => ({ file, date: today(), side: "", state: "waiting", pdf: /\.pdf$/i.test(file.name) })),
    );
  }
  async function run(e) {
    e.preventDefault();
    if (!patient || !items.length) return;
    S("working");
    E("");
    const finished = [];
    // One image after another: each analysis already uses the whole processor.
    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      try {
        set(i, { state: "uploading…" });
        const body = new FormData();
        body.append("file", it.file);
        if (it.date) body.append("scan_date", it.date);
        if (it.side) body.append("breast_side", it.side);
        const study = (await api.post(`/patients/${patient}/studies`, body)).data;
        const twin = study.sequence_metadata?.same_file_as_study;
        if (study.validation_status === "reference_only") {
          set(i, { state: "saved as a reference document (not analysed)" });
          continue;
        }
        set(i, { state: "analysing…", twin });
        const r = (await api.post("/analyses", { study_id: study.id })).data;
        finished.push(r.prediction.id);
        set(i, { state: "done", outcome: r.outcome, id: r.prediction.id });
      } catch (x) {
        set(i, { state: "failed", problem: messageOf(x) });
      }
    }
    S("done");
    if (items.length === 1 && finished.length === 1 && mounted.current) nav(`/analysis/${finished[0]}`);
  }
  const images = items.filter((x) => !x.pdf).length;
  const doneIds = items.filter((x) => x.id);
  return (
    <>
      <Heading eyebrow="WORKSPACE / AI ANALYSIS" title="New ultrasound analysis">
        Upload one or more breast ultrasound images of one patient. Five models check every image and vote. You also
        see why, the important area, and similar reference images.
      </Heading>
      <Banner tone="warning">
        Research use only. The prediction is a model output for decision-support research, not a medical diagnosis.
      </Banner>
      <form className="panel form" onSubmit={run}>
        <label>
          Patient
          <select
            required
            value={patient}
            disabled={phase === "working"}
            onChange={(e) => {
              I(e.target.value);
              E("");
            }}
          >
            <option value="">Select patient</option>
            {patients.map((p) => (
              <option key={p.id} value={p.id}>
                {p.patient_code} · {p.display_name}
              </option>
            ))}
          </select>
        </label>
        <label>
          Ultrasound images (PNG/JPEG) or PDF documents
          <input
            type="file"
            multiple
            accept=".png,.jpg,.jpeg,.pdf,image/png,image/jpeg,application/pdf"
            required
            disabled={phase === "working"}
            onChange={(e) => choose(e.target.files || [])}
          />
        </label>
        <p className="wide muted">
          Up to {MAX_FILES} files, 10 MB each. Set the date of the scan, so that you can compare it with an earlier one.
          Use de-identified grayscale B-mode ultrasound images. Colour photographs are rejected. PDF files are stored,
          not analysed.
        </p>
        {error && (
          <div className="wide">
            <Banner tone="error">{error}</Banner>
          </div>
        )}
        {items.length > 0 && (
          <div className="wide">
            <table className="upload-list">
              <thead>
                <tr>
                  <th>File</th>
                  <th>Scan date</th>
                  <th>Breast</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {items.map((x, i) => (
                  <tr key={`${x.file.name}-${i}`}>
                    <td>{x.file.name}</td>
                    <td>
                      <input
                        type="date"
                        aria-label={`Scan date of ${x.file.name}`}
                        max={today()}
                        value={x.date}
                        disabled={phase !== "choose"}
                        onChange={(e) => set(i, { date: e.target.value })}
                      />
                    </td>
                    <td>
                      <select
                        aria-label={`Breast side of ${x.file.name}`}
                        value={x.side}
                        disabled={phase !== "choose"}
                        onChange={(e) => set(i, { side: e.target.value })}
                      >
                        <option value="">not recorded</option>
                        <option value="left">left</option>
                        <option value="right">right</option>
                      </select>
                    </td>
                    <td>
                      {x.state === "done" ? (
                        <>
                          <OutcomeTag outcome={x.outcome} /> <Link to={`/analysis/${x.id}`}>View</Link>
                        </>
                      ) : x.state === "failed" ? (
                        <span className="failed">{x.problem}</span>
                      ) : (
                        x.state
                      )}
                      {x.twin && <small className="muted"> This patient already has this same file (study #{x.twin}).</small>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {phase === "done" && (
          <div className="wide">
            <Banner>
              Finished: {doneIds.length} of {images} images analysed.{" "}
              <Link to={`/patients/${patient}`}>Open the patient</Link>
              {doneIds.length > 1 && (
                <>
                  {" "}
                  or <Link to={`/patients/${patient}/compare`}>compare the images</Link>
                </>
              )}
              .
            </Banner>
          </div>
        )}
        <div className="wide">
          <button className="primary" disabled={phase !== "choose" || !patient || !items.length}>
            {phase === "working"
              ? "Working…"
              : items.length && !images
                ? "Upload reference document"
                : images > 1
                  ? `Upload and analyse ${images} images`
                  : "Upload and analyse"}
          </button>
        </div>
      </form>
    </>
  );
}
