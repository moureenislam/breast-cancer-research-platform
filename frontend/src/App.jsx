import React, { createContext, useContext, useEffect, useRef, useState } from "react";
import { Link, Navigate, NavLink, Route, Routes, useNavigate, useParams } from "react-router-dom";
import {
  api,
  Banner,
  ClassTag,
  dayOf,
  download,
  getToken,
  Heading,
  messageOf,
  METHOD_NAMES,
  MetricTable,
  OUTCOMES,
  OutcomeTag,
  pct,
  ProtectedImage,
  setToken,
} from "./shared";
import Dashboard from "./Dashboard";
import NewAnalysis from "./NewAnalysis";
import Compare from "./Compare";
import { PredictionHistory, PredictionTable, Timeline } from "./History";
import { AskPanel, EvidencePanel, ReviewPanel } from "./ResultPanels";

const Auth = createContext(null);
const useAuth = () => useContext(Auth);
function AppLayout({ children }) {
  const { user, logout } = useAuth();
  return (
    <div className="app">
      <aside>
        <Link className="brand" to="/dashboard">
          <b>BC</b>
          <span>
            Breast AI<small>Research workspace</small>
          </span>
        </Link>
        <nav>
          <NavLink to="/dashboard">Overview</NavLink>
          <NavLink to="/patients">Patients</NavLink>
          <NavLink to="/analysis/new">New analysis</NavLink>
          <NavLink to="/history">Prediction history</NavLink>
          <NavLink to="/reports">Reports</NavLink>
          <NavLink to="/references">Reference images</NavLink>
          <NavLink to="/model">Model information</NavLink>
          {user?.role === "admin" && (
            <>
              <NavLink to="/admin/users">User management</NavLink>
              <NavLink to="/admin/audit">Audit logs</NavLink>
            </>
          )}
        </nav>
        <div className="account">
          <span>
            {user?.full_name}
            <small>{user?.role}</small>
          </span>
          <Link to="/profile">Profile & settings</Link>
          <button className="quiet" onClick={logout}>
            Sign out
          </button>
        </div>
      </aside>
      <main>
        <header>
          <span>Explainable breast imaging research</span>
          <span className="badge">Research use only</span>
        </header>
        {children}
      </main>
    </div>
  );
}
function Protected({ children }) {
  const { user } = useAuth();
  return user ? children : <Navigate to="/login" replace />;
}
function Login() {
  const { setSession } = useAuth(),
    nav = useNavigate(),
    [email, E] = useState(""),
    [password, P] = useState(""),
    [error, S] = useState("");
  async function submit(e) {
    e.preventDefault();
    try {
      const r = await api.post("/auth/login", { email, password });
      setSession(r.data.user, r.data.access_token);
      nav("/dashboard");
    } catch (err) {
      S(messageOf(err));
    }
  }
  return (
    <div className="login">
      <div className="login-card">
        <Link className="brand" to="/">
          <b>BC</b>
          <span>
            Breast AI<small>Research workspace</small>
          </span>
        </Link>
        <h1>Welcome back</h1>
        <p>Sign in to your research workspace.</p>
        <form onSubmit={submit}>
          <label>
            Email
            <input
              type="email"
              required
              autoComplete="email"
              value={email}
              onChange={(e) => E(e.target.value)}
            />
          </label>
          <label>
            Password
            <input
              type="password"
              required
              autoComplete="current-password"
              value={password}
              onChange={(e) => P(e.target.value)}
            />
          </label>
          {error && <Banner tone="error">{error}</Banner>}
          <button className="primary">Sign in</button>
        </form>
        <p>
          New researcher? <Link to="/register">Create an account</Link>
        </p>
      </div>
    </div>
  );
}
function Register() {
  const { setSession } = useAuth(),
    nav = useNavigate(),
    [f, F] = useState({ full_name: "", email: "", password: "" }),
    [confirm, C] = useState(""),
    [error, E] = useState("");
  async function submit(e) {
    e.preventDefault();
    if (f.password !== confirm) {
      E("Passwords do not match.");
      return;
    }
    try {
      const r = await api.post("/auth/register", f);
      setSession(r.data.user, r.data.access_token);
      nav("/dashboard");
    } catch (err) {
      E(messageOf(err));
    }
  }
  return (
    <div className="login">
      <div className="login-card">
        <h1>Create researcher account</h1>
        <p>Self-registration creates researcher access. Administrator access is managed separately.</p>
        <form onSubmit={submit}>
          <label>
            Full name
            <input
              required
              maxLength="160"
              value={f.full_name}
              onChange={(e) => F({ ...f, full_name: e.target.value })}
            />
          </label>
          <label>
            Email
            <input
              type="email"
              required
              autoComplete="email"
              value={f.email}
              onChange={(e) => F({ ...f, email: e.target.value })}
            />
          </label>
          <label>
            Password (12–72 characters)
            <input
              type="password"
              minLength="12"
              maxLength="72"
              required
              autoComplete="new-password"
              value={f.password}
              onChange={(e) => F({ ...f, password: e.target.value })}
            />
          </label>
          <label>
            Confirm password
            <input
              type="password"
              required
              autoComplete="new-password"
              value={confirm}
              onChange={(e) => C(e.target.value)}
            />
          </label>
          {error && <Banner tone="error">{error}</Banner>}
          <button className="primary">Create account</button>
        </form>
        <Link to="/login">Back to sign in</Link>
      </div>
    </div>
  );
}
function PatientList() {
  const [items, I] = useState([]),
    [q, Q] = useState(""),
    [error, E] = useState(""),
    [loading, L] = useState(true);
  useEffect(() => {
    L(true);
    api
      .get("/patients", { params: { q } })
      .then((r) => I(r.data.items))
      .catch((x) => E(messageOf(x)))
      .finally(() => L(false));
  }, [q]);
  return (
    <>
      <Heading
        eyebrow="WORKSPACE / RECORDS"
        title="Patients"
        action={
          <Link className="primary linkbtn" to="/patients/new">
            Add patient
          </Link>
        }
      >
        De-identified patient records you created.
      </Heading>
      <section className="panel">
        <div className="toolbar">
          <input
            aria-label="Search patients"
            placeholder="Search patient name or code"
            value={q}
            onChange={(e) => Q(e.target.value)}
          />
        </div>
        {error && <Banner tone="error">{error}</Banner>}
        {loading ? (
          <p>Loading…</p>
        ) : items.length ? (
          <table>
            <thead>
              <tr>
                <th>Patient code</th>
                <th>Name</th>
                <th>Registered</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {items.map((p) => (
                <tr key={p.id}>
                  <td>{p.patient_code}</td>
                  <td>{p.display_name}</td>
                  <td>{new Date(p.created_at).toLocaleDateString()}</td>
                  <td>
                    <Link to={`/patients/${p.id}`}>View</Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <div className="empty">
            No patients found. <Link to="/patients/new">Add patient</Link>
          </div>
        )}
      </section>
    </>
  );
}
function PatientForm() {
  const nav = useNavigate(),
    { id } = useParams(),
    [f, F] = useState({ patient_code: "", display_name: "", birth_date: "", sex: "", notes: "" }),
    [error, E] = useState("");
  useEffect(() => {
    if (id)
      api
        .get(`/patients/${id}`)
        .then((r) => F({ ...r.data, birth_date: r.data.birth_date || "" }))
        .catch((x) => E(messageOf(x)));
  }, [id]);
  async function submit(e) {
    e.preventDefault();
    const data = { ...f, birth_date: f.birth_date || null };
    try {
      const r = id ? await api.patch(`/patients/${id}`, data) : await api.post("/patients", data);
      nav(`/patients/${r.data.id}`);
    } catch (x) {
      E(messageOf(x));
    }
  }
  return (
    <>
      <Heading eyebrow="WORKSPACE / PATIENTS" title={id ? "Edit patient" : "Add patient"}>
        Use a de-identified code and store only details needed for research.
      </Heading>
      <form className="panel form" onSubmit={submit}>
        <label>
          Patient code
          <input
            required
            maxLength="64"
            value={f.patient_code}
            onChange={(e) => F({ ...f, patient_code: e.target.value })}
          />
        </label>
        <label>
          Display name / research label
          <input
            required
            maxLength="160"
            value={f.display_name}
            onChange={(e) => F({ ...f, display_name: e.target.value })}
          />
        </label>
        <label>
          Date of birth (optional)
          <input
            type="date"
            value={f.birth_date || ""}
            onChange={(e) => F({ ...f, birth_date: e.target.value })}
          />
        </label>
        <label>
          Sex (optional)
          <input maxLength="32" value={f.sex || ""} onChange={(e) => F({ ...f, sex: e.target.value })} />
        </label>
        <label className="wide">
          Notes
          <textarea
            maxLength="5000"
            value={f.notes || ""}
            onChange={(e) => F({ ...f, notes: e.target.value })}
          />
        </label>
        {error && (
          <div className="wide">
            <Banner tone="error">{error}</Banner>
          </div>
        )}
        <div className="wide actions">
          <button className="primary">{id ? "Save changes" : "Create patient"}</button>
          <Link to={id ? `/patients/${id}` : "/patients"}>Cancel</Link>
        </div>
      </form>
    </>
  );
}
function PatientProfile() {
  const { id } = useParams(),
    nav = useNavigate(),
    [data, D] = useState(null),
    [error, E] = useState(""),
    [busy, B] = useState(false);
  async function analyse(studyId) {
    B(true);
    try {
      const r = await api.post("/analyses", { study_id: studyId });
      nav(`/analysis/${r.data.prediction.id}`);
    } catch (x) {
      E(messageOf(x));
    } finally {
      B(false);
    }
  }
  async function load() {
    try {
      const r = await api.get(`/patients/${id}/history`);
      D(r.data);
    } catch (x) {
      E(messageOf(x));
    }
  }
  useEffect(() => {
    load();
  }, [id]);
  async function change(studyId, patch) {
    try {
      await api.patch(`/studies/${studyId}`, patch);
      await load();
    } catch (x) {
      E(messageOf(x));
    }
  }
  async function remove() {
    if (
      !window.confirm(
        "Delete this patient and their linked studies, predictions, and reports? This cannot be undone.",
      )
    )
      return;
    try {
      await api.delete(`/patients/${id}`);
      nav("/patients");
    } catch (x) {
      E(messageOf(x));
    }
  }
  if (error)
    return (
      <>
        <Heading eyebrow="PATIENT" title="Patient profile" />
        <Banner tone="error">{error}</Banner>
      </>
    );
  if (!data) return <p className="page-loading">Loading patient…</p>;
  const p = data.patient;
  return (
    <>
      <Heading
        eyebrow="WORKSPACE / PATIENTS / PROFILE"
        title={p.display_name}
        action={
          <div className="actions">
            <Link className="secondary linkbtn" to={`/patients/${id}/edit`}>
              Edit
            </Link>
            <Link className="primary linkbtn" to={`/analysis/new?patient=${id}`}>
              New analysis
            </Link>
            {new Set(data.predictions.map((x) => x.study.id)).size > 1 && (
              <Link className="secondary linkbtn" to={`/patients/${id}/compare`}>
                Compare scans
              </Link>
            )}
            <button className="danger" onClick={remove}>
              Delete
            </button>
          </div>
        }
      >
        {p.patient_code}
      </Heading>
      <section className="panel">
        <h2>Patient information</h2>
        <p>
          Registered {new Date(p.created_at).toLocaleString()} · Date of birth{" "}
          {p.birth_date || "not recorded"} · Sex {p.sex || "not recorded"}
        </p>
        <p>{p.notes || "No notes"}</p>
      </section>
      <section className="panel">
        <h2>Studies</h2>
        {data.studies.length ? (
          <table>
            <thead>
              <tr>
                <th>Study</th>
                <th>File</th>
                <th>Type</th>
                <th>Scan date</th>
                <th>Breast</th>
                <th>Status</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {data.studies.map((s) => (
                <tr key={s.id}>
                  <td>#{s.id}</td>
                  <td>{s.original_filename}</td>
                  <td>{s.modality}</td>
                  <td>
                    <input
                      type="date"
                      aria-label={`Scan date of study ${s.id}`}
                      defaultValue={s.scan_date || ""}
                      onBlur={(e) => e.target.value !== (s.scan_date || "") && change(s.id, { scan_date: e.target.value || null })}
                    />
                  </td>
                  <td>
                    <select
                      aria-label={`Breast side of study ${s.id}`}
                      value={s.breast_side || ""}
                      onChange={(e) => change(s.id, { breast_side: e.target.value || null })}
                    >
                      <option value="">not recorded</option>
                      <option value="left">left</option>
                      <option value="right">right</option>
                    </select>
                  </td>
                  <td>{s.validation_status.replaceAll("_", " ")}</td>
                  <td>
                    {s.validation_status !== "reference_only" && (
                      <button onClick={() => analyse(s.id)} disabled={busy}>
                        {s.validation_status === "analyzed" ? "Analyse again" : "Analyse"}
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <div className="empty">
            No studies yet. <Link to={`/analysis/new?patient=${id}`}>Upload an ultrasound image</Link>
          </div>
        )}
      </section>
      <section className="panel">
        <h2>Prediction history</h2>
        {data.predictions.length ? (
          <>
            <Timeline rows={data.predictions.map((x) => x.summary)} />
            <PredictionTable rows={data.predictions.map((x) => x.summary)} />
          </>
        ) : (
          <div className="empty">No analysis data available yet.</div>
        )}
      </section>
      <section className="panel">
        <h2>Reports</h2>
        {data.reports.length ? (
          data.reports.map((r) => (
            <p key={r.id}>
              Report {r.id} ·{" "}
              <a
                href={`${api.defaults.baseURL}/reports/${r.id}/download`}
                onClick={async (e) => {
                  e.preventDefault();
                  await download(`/reports/${r.id}/download`, `report-${r.id}.pdf`);
                }}
              >
                Download PDF
              </a>
            </p>
          ))
        ) : (
          <div className="empty">No reports available.</div>
        )}
      </section>
    </>
  );
}
function Heatmaps({ prediction, study }) {
  const details = prediction.details,
    [view, V] = useState("combined");
  const views = [
    ["combined", "All agreeing models", "Average heatmap of the models that voted for this class"],
    ...(details
      ? [
          ["outline", "Most important area", "The yellow line marks the area that influenced the result most"],
          ...(details.lesion_key
            ? [["lesion", "Outline by our own model", "The blue line is the lesion outline drawn by our own model (no line = no lesion found)"]]
            : []),
          ...details.models.map((m) => [
            m.architecture,
            m.name,
            `${m.name} (${METHOD_NAMES[m.xai_method] || m.xai_method}), heatmap for “${m.predicted_class}”`,
          ]),
        ]
      : []),
  ];
  const caption = details ? views.find(([k]) => k === view)[2] : `Heatmap for “${prediction.predicted_class}”`;
  return (
    <section className="panel">
      <h2>Where did the models look? (Explainable AI)</h2>
      <p className="muted">
        Red and yellow areas influenced the result most, blue areas least. This shows where the models looked. It
        is not proof that a lesion is there.
      </p>
      {details && (
        <div className="tabs" role="group" aria-label="Heatmap view">
          {views.map(([key, label]) => (
            <button key={key} aria-pressed={view === key} onClick={() => V(key)}>
              {label}
            </button>
          ))}
        </div>
      )}
      <div className="xai-grid">
        <figure>
          {study?.mime_type?.startsWith("image/") ? (
            <ProtectedImage path={`/studies/${study.id}/image`} alt="Uploaded ultrasound image" />
          ) : (
            <div className="empty">Original image unavailable.</div>
          )}
          <figcaption>Uploaded image · {study.original_filename}</figcaption>
        </figure>
        <figure>
          {prediction.explanation_key ? (
            <ProtectedImage
              path={`/predictions/${prediction.id}/explanation?view=${view}`}
              alt="Grad-CAM heatmap overlay"
            />
          ) : (
            <div className="empty">No saved explanation for this analysis.</div>
          )}
          <figcaption>{caption}</figcaption>
        </figure>
      </div>
      {!["outline", "lesion"].includes(view) && (
        <div className="heat-legend" aria-hidden="true">
          <span>low influence</span>
          <i />
          <span>high influence</span>
        </div>
      )}
    </section>
  );
}
function ReferenceFigure({ item, children }) {
  return (
    <figure>
      <ProtectedImage path={`/references/${item.id}/image`} alt={`${item.label} reference image`} />
      <figcaption>{children}</figcaption>
    </figure>
  );
}
function SignsTable() {
  return (
    <>
      <h3>Signs to compare by eye</h3>
      <MetricTable
        head={["Sign", "More often benign", "More often malignant"]}
        rows={[
          ["Shape", "Oval or round", "Irregular"],
          ["Edge", "Smooth and clear", "Spiky, angular or unclear"],
          ["Direction", "Wider than tall", "Taller than wide"],
          ["Behind the lesion", "No change, or brighter", "Dark shadow"],
        ]}
      />
      <p className="muted">
        General guidance based on the ACR BI-RADS ultrasound terms. The models did not measure these signs, and no
        single sign gives a diagnosis.
      </p>
    </>
  );
}
function SimilarReferences({ references }) {
  return (
    <section className="panel">
      <div className="panel-title">
        <h2>Compare with reference images</h2>
        <Link to="/references">Open the reference library</Link>
      </div>
      <p className="muted">
        The most similar labelled images of each class, chosen by the models. A yellow outline is the lesion marked
        by experts. Similarity goes up to 1.00. Similar pictures can still have a different diagnosis.
      </p>
      <div className="reference-columns">
        {Object.entries(references.per_class).map(([label, items]) => (
          <div key={label}>
            <h3>
              <ClassTag name={label} />
            </h3>
            {items.map((item) => (
              <ReferenceFigure item={item} key={item.id}>
                Similarity {item.similarity.toFixed(2)}
              </ReferenceFigure>
            ))}
          </div>
        ))}
      </div>
      <SignsTable />
    </section>
  );
}
function Result() {
  const { id } = useParams(),
    [d, D] = useState(null),
    [model, M] = useState(null),
    [err, E] = useState(""),
    [busy, B] = useState(false);
  useEffect(() => {
    api
      .get(`/predictions/${id}`)
      .then((r) => D(r.data))
      .catch((x) => E(messageOf(x)));
    api
      .get("/model/contract")
      .then((r) => M(r.data))
      .catch(() => {});
  }, [id]);
  async function report() {
    B(true);
    try {
      const r = await api.post(`/predictions/${id}/reports`);
      await download(r.data.download_url, `analysis-report-${id}.pdf`);
    } catch (x) {
      E(messageOf(x));
    } finally {
      B(false);
    }
  }
  if (err && !d)
    return (
      <>
        <Heading eyebrow="ANALYSIS" title="Analysis result" />
        <Banner tone="error">{err}</Banner>
      </>
    );
  if (!d) return <p className="page-loading">Loading saved result…</p>;
  const p = d.prediction,
    details = p.details;
  const probs = Object.entries(p.probabilities || {}).sort((a, b) => b[1] - a[1]);
  // Measured results describe only the version that made this prediction.
  const sameModel = model?.model?.name === p.model_name && model?.model?.version === p.model_version;
  const test = sameModel ? model.evaluation?.test : null;
  const track = sameModel && details ? model.evaluation?.agreement?.[details.votes_for_result] : null;
  const rule = sameModel ? model.evaluation?.result_rule : null;
  const meaning = {
    malignant: "The models found this image most similar to malignant cases. An expert must review it.",
    possible_malignant: "At least one model says malignant. This is not a harmless result: an expert must review it.",
    inconclusive: "The models gave no clear answer. The possibilities are listed on the right. An expert should review the image.",
    benign: "No model says malignant. A model can still be wrong.",
    normal: "No model says malignant. A model can still be wrong.",
  }[d.outcome];
  return (
    <>
      <Heading eyebrow={`ANALYSIS / #${p.id} / ${d.patient.patient_code}`} title="AI analysis result">
        Research prediction, not a medical diagnosis.
      </Heading>
      <Banner tone="warning">
        This system is a research and decision-support tool and is not a substitute for professional medical
        diagnosis.
      </Banner>
      {details?.warnings.map((w) => (
        <Banner tone={w.code === "split_vote" && d.outcome !== "malignant" ? "warning" : "error"} key={w.code}>
          {w.text}
        </Banner>
      ))}
      {err && <Banner tone="error">{err}</Banner>}
      <section className="panel result">
        <div>
          <h2>Result</h2>
          <OutcomeTag outcome={d.outcome} large />
          <p className="meaning">{meaning}</p>
          {details && (
            <p className="votes">
              <b>
                {details.votes_for_result} of {details.models_total} models
              </b>{" "}
              say {p.predicted_class}
              {details.vote_weight != null && ` and hold ${pct(details.vote_weight, 0)} of the vote`}
            </p>
          )}
          {track?.n > 0 && (
            <p>
              In testing, {track.correct} of {track.n} images with this many matching votes were classified correctly.
            </p>
          )}
          <p className="muted">
            {p.model_name} · v{p.model_version} · {new Date(p.created_at).toLocaleString()} · {p.processing_ms} ms
          </p>
        </div>
        <div>
          <h2>{["inconclusive", "possible_malignant"].includes(d.outcome) ? "Possibilities" : "Chance of each class"}</h2>
          {probs.map(([k, v]) => (
            <div className="probability" key={k}>
              <ClassTag name={k} />
              <b>{pct(v)}</b>
              <progress max="1" value={v} aria-label={`${k} probability`} />
            </div>
          ))}
        </div>
      </section>
      {details && (
        <>
          <section className="panel">
            <h2>What each model says</h2>
            <MetricTable
              head={["Model", "Says", "Vote weight", ...Object.keys(p.probabilities).map((c) => `Chance ${c}`)]}
              rows={details.models.map((m) => [
                m.name,
                <ClassTag name={m.predicted_class} />,
                m.weight == null ? "equal" : pct(m.weight, 0),
                ...Object.keys(p.probabilities).map((c) => pct(m.probabilities[c])),
              ])}
            />
            <p className="muted">Models that made fewer mistakes during development have more weight in the vote.</p>
          </section>
          <section className="panel">
            <h2>Why this result?</h2>
            <ul className="reasons">
              {details.explanation.map((line) => (
                <li key={line}>{line}</li>
              ))}
            </ul>
          </section>
        </>
      )}
      <Heatmaps prediction={p} study={d.study} />
      {details && <EvidencePanel details={details} />}
      <AskPanel prediction={p} key={p.id} />
      {details && <SimilarReferences references={details.references} />}
      {test && (
        <section className="panel">
          <h2>How reliable is this system?</h2>
          <p className="muted">Measured on {test.n} test images that were not used for training.</p>
          <div className="cards compact">
            {[
              ["Accuracy", pct(test.accuracy)],
              ["Precision", pct(test.macro_precision)],
              ["Recall", pct(test.macro_recall)],
              ["F1 score", test.macro_f1.toFixed(3)],
            ].map(([k, v]) => (
              <div className="card" key={k}>
                <span>{k}</span>
                <strong>{v}</strong>
              </div>
            ))}
          </div>
          {rule && (
            <p>
              Of the {Object.values(rule.malignant_images).reduce((a, b) => a + b, 0)} malignant test images,{" "}
              {rule.malignant_images.malignant + rule.malignant_images.possible_malignant} were shown as malignant or
              possible malignant, {rule.malignant_images.inconclusive} as inconclusive and {rule.malignant_images.clear}{" "}
              as benign or normal.
            </p>
          )}
          <Link to="/model">All measurements and limitations</Link>
        </section>
      )}
      <ReviewPanel
        prediction={p}
        key={`review-${p.id}`}
        onSaved={(saved) => D((old) => ({ ...old, prediction: { ...old.prediction, ...saved } }))}
      />
      <section className="panel">
        <div className="actions">
          <button className="primary" onClick={report} disabled={busy}>
            {busy ? "Generating…" : "Generate and download PDF report"}
          </button>
          <Link to={`/patients/${d.patient.id}`}>Patient history</Link>
          <Link to={`/patients/${d.patient.id}/compare`}>Compare with another scan</Link>
          <Link to={`/analysis/new?patient=${d.patient.id}`}>New analysis</Link>
        </div>
      </section>
    </>
  );
}
const PAGE_SIZE = 12;
function References() {
  const [label, L] = useState("malignant"),
    [items, I] = useState([]),
    [counts, C] = useState({}),
    [busy, B] = useState(true),
    [err, E] = useState("");
  // Each request belongs to one class; a late answer for another class is ignored.
  const wanted = useRef(label);
  async function load(cls, offset) {
    wanted.current = cls;
    B(true);
    try {
      const r = await api.get("/references", { params: { label: cls, offset, limit: PAGE_SIZE } });
      if (wanted.current !== cls) return;
      C(r.data.class_counts);
      I((old) => (offset ? [...old, ...r.data.items] : r.data.items));
    } catch (x) {
      E(messageOf(x));
    }
    B(false);
  }
  useEffect(() => {
    I([]);
    load(label, 0);
  }, [label]);
  return (
    <>
      <Heading eyebrow="RESEARCH / REFERENCE LIBRARY" title="Reference images">
        Labelled breast ultrasound images to compare with your own image.
      </Heading>
      {err && <Banner tone="error">{err}</Banner>}
      <section className="panel">
        <SignsTable />
      </section>
      <section className="panel">
        <div className="tabs" role="group" aria-label="Class">
          {["malignant", "benign", "normal"].map((c) => (
            <button key={c} aria-pressed={label === c} onClick={() => L(c)}>
              {c}
              {counts[c] ? ` (${counts[c]})` : ""}
            </button>
          ))}
        </div>
        <p className="muted">A yellow outline is the lesion marked by experts. Normal images have no outline.</p>
        <div className="reference-grid">
          {items.map((item) => (
            <ReferenceFigure item={item} key={item.id}>
              {item.source}
            </ReferenceFigure>
          ))}
        </div>
        {items.length < (counts[label] || 0) && (
          <button onClick={() => load(label, items.length)} disabled={busy}>
            {busy ? "Loading…" : "Show more"}
          </button>
        )}
        <p className="muted">
          Source: training images of the BUSI dataset. W. Al-Dhabyani, M. Gomaa, H. Khaled, A. Fahmy, “Dataset of
          breast ultrasound images”, Data in Brief 28 (2020) 104863.
        </p>
      </section>
    </>
  );
}
function Reports() {
  const [rows, R] = useState([]),
    [err, E] = useState("");
  useEffect(() => {
    api
      .get("/reports")
      .then((r) => R(r.data))
      .catch((x) => E(messageOf(x)));
  }, []);
  return (
    <>
      <Heading eyebrow="WORKSPACE / REPORTS" title="Reports">
        PDFs generated from saved model predictions.
      </Heading>
      {err && <Banner tone="error">{err}</Banner>}
      <section className="panel">
        {rows.length ? (
          <table>
            <thead>
              <tr>
                <th>Report</th>
                <th>Patient</th>
                <th>Result</th>
                <th>Created</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {rows.map((x) => (
                <tr key={x.report.id}>
                  <td>#{x.report.id}</td>
                  <td>{x.patient_code}</td>
                  <td>
                    <OutcomeTag outcome={x.outcome} />
                  </td>
                  <td>{new Date(x.report.created_at).toLocaleString()}</td>
                  <td>
                    <button
                      onClick={() =>
                        download(`/reports/${x.report.id}/download`, `report-${x.report.id}.pdf`)
                      }
                    >
                      Download
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <div className="empty">No reports available.</div>
        )}
      </section>
    </>
  );
}
function Profile() {
  const { user, setSession, logout } = useAuth(),
    [name, N] = useState(user.full_name),
    [current, C] = useState(""),
    [next, S] = useState(""),
    [msg, M] = useState("");
  async function save(e) {
    e.preventDefault();
    try {
      const r = await api.patch("/auth/profile", { full_name: name });
      setSession(r.data, getToken());
      M("Profile updated.");
    } catch (x) {
      M(messageOf(x));
    }
  }
  async function password(e) {
    e.preventDefault();
    try {
      await api.post("/auth/password", { current_password: current, new_password: next });
      M("Password changed. Please sign in again.");
      setTimeout(logout, 1000);
    } catch (x) {
      M(messageOf(x));
    }
  }
  return (
    <>
      <Heading eyebrow="ACCOUNT" title="Profile and settings">
        {user.email} · {user.role}
      </Heading>
      {msg && <Banner>{msg}</Banner>}
      <form className="panel form" onSubmit={save}>
        <h2 className="wide">Profile</h2>
        <label className="wide">
          Full name
          <input required value={name} onChange={(e) => N(e.target.value)} />
        </label>
        <button className="primary">Save profile</button>
      </form>
      <form className="panel form" onSubmit={password}>
        <h2 className="wide">Change password</h2>
        <label>
          Current password
          <input type="password" required value={current} onChange={(e) => C(e.target.value)} />
        </label>
        <label>
          New password (12+ characters)
          <input type="password" minLength="12" required value={next} onChange={(e) => S(e.target.value)} />
        </label>
        <button className="primary">Change password</button>
      </form>
    </>
  );
}
function Model() {
  const [c, C] = useState(null),
    [err, E] = useState("");
  useEffect(() => {
    api
      .get("/model/contract")
      .then((r) => C(r.data))
      .catch((x) => E(messageOf(x)));
  }, []);
  if (err)
    return (
      <>
        <Heading eyebrow="RESEARCH / MODEL CARD" title="Model information" />
        <Banner tone="error">{err}</Banner>
      </>
    );
  if (!c) return <p className="page-loading">Loading model card…</p>;
  const t = c.evaluation?.test?.per_class ? c.evaluation.test : null;
  const ci = c.evaluation?.test_ci95;
  const members = c.model?.members || [];
  const names = Object.fromEntries(members.map((m) => [m.architecture, m.name]));
  const loc = c.xai?.evaluation?.localisation_test_lesion_images;
  const blur = c.xai?.evaluation?.blur_test;
  const agreement = c.evaluation?.agreement;
  const rule = c.evaluation?.result_rule;
  const cv = c.evaluation?.cross_validation;
  const outline = c.evaluation?.outline;
  const own = members.find((m) => m.architecture === "lesionnet");
  const f3 = (v) => (v == null ? "—" : v.toFixed(3));
  const range = (k) => ci && `95% CI ${f3(ci[k][0])}–${f3(ci[k][1])}`;
  return (
    <>
      <Heading eyebrow="RESEARCH / MODEL CARD" title={c.model?.name || "Model information"}>
        {c.ready ? "Verified and active" : "Not available"} · contract status {c.status}
      </Heading>
      {!c.ready && (
        <Banner tone="error">
          AI analysis is disabled: {(c.blockers || []).join("; ") || "the model contract is not satisfied."}
        </Banner>
      )}
      <section className="panel">
        <h2>Summary</h2>
        <dl>
          <dt>Intended use</dt>
          <dd>{c.intended_use}</dd>
          <dt>Models</dt>
          <dd>
            {members.map((m) => m.name).join(", ")}, each pre-trained on {c.model?.pretrained_on} and fine-tuned on
            breast ultrasound images (transfer learning). They run in parallel.
          </dd>
          {own && (
            <>
              <dt>Our own model</dt>
              <dd>
                {own.name} was designed for this project. It draws the lesion, scores the lesion, the tissue around it and
                the whole image separately, and adds the scores. The parts of the sum are its explanation.
              </dd>
            </>
          )}
          <dt>How the result is chosen</dt>
          <dd>{c.model?.rule}</dd>
          <dt>Classes</dt>
          <dd>{c.model?.classes?.join(", ")}</dd>
          <dt>Input</dt>
          <dd>
            {c.input?.modality}; {c.input?.preprocessing}
          </dd>
          <dt>Dataset</dt>
          <dd>
            {c.dataset?.name}, {c.dataset?.usable_images} usable images. {c.dataset?.duplicate_handling}
          </dd>
          <dt>Citation</dt>
          <dd>{c.dataset?.citation}</dd>
          <dt>Reference images</dt>
          <dd>
            {c.references?.images}. {c.references?.source}
          </dd>
        </dl>
      </section>
      {t && (
        <section className="panel">
          <h2>Results on {t.n} test images</h2>
          <div className="cards compact">
            {[
              ["Accuracy", f3(t.accuracy), range("accuracy")],
              ["Precision", f3(t.macro_precision), "average of the three classes"],
              ["Recall", f3(t.macro_recall), "average of the three classes"],
              ["F1 score", f3(t.macro_f1), range("macro_f1")],
              ["ROC-AUC", f3(t.macro_roc_auc_ovr), range("macro_roc_auc_ovr")],
              ["Malignant found", f3(t.malignant_vs_rest.sensitivity), range("malignant_sensitivity")],
              ["Specificity", f3(t.macro_specificity), "average of the three classes"],
              [
                "Time per image",
                `${c.evaluation.latency_cpu?.parallel_ms_mean?.toFixed(0)} ms`,
                "all models with heatmaps, on this type of processor",
              ],
            ].map(([k, v, s]) => (
              <div className="card" key={k}>
                <span>{k}</span>
                <strong>{v}</strong>
                <small>{s}</small>
              </div>
            ))}
          </div>
          <h3>Per class</h3>
          <MetricTable
            head={["Class", "Precision", "Recall (sensitivity)", "Specificity", "F1", "ROC-AUC", "Images"]}
            rows={Object.entries(t.per_class).map(([k, v]) => [
              k,
              f3(v.precision),
              f3(v.recall_sensitivity),
              f3(v.specificity),
              f3(v.f1),
              f3(v.roc_auc_ovr),
              v.support,
            ])}
          />
          <h3>Confusion matrix (rows = true class, columns = predicted)</h3>
          <MetricTable
            head={["", ...c.model.classes]}
            rows={t.confusion_matrix.map((row, i) => [c.model.classes[i], ...row])}
          />
        </section>
      )}
      {rule && (
        <section className="panel">
          <h2>What the final status means in testing</h2>
          <p className="muted">
            A plain “benign” or “normal” is never shown when any model says malignant. Below a chance of{" "}
            {pct(rule.limit, 0)} the result is inconclusive.
          </p>
          <MetricTable
            head={["Shown to the user", "Malignant test images", "Benign and normal test images"]}
            rows={[
              ["Malignant", "malignant"],
              ["Inconclusive – possible malignant", "possible_malignant"],
              ["Inconclusive", "inconclusive"],
              ["Benign or normal", "clear"],
            ].map(([name, k]) => [name, rule.malignant_images[k], rule.other_images[k]])}
          />
          <p>
            {pct(rule.decided_share, 0)} of the test images got a clear answer, and {pct(rule.accuracy_when_decided)} of
            those answers were right.
          </p>
        </section>
      )}
      {agreement && (
        <section className="panel">
          <h2>Agreement matters</h2>
          <MetricTable
            head={["Models that agree", "Test images", "Correct", "Accuracy"]}
            rows={Object.entries(agreement)
              .sort((a, b) => b[0] - a[0])
              .map(([k, v]) => [`${k} of ${members.length}`, v.n, v.correct, v.accuracy == null ? "—" : pct(v.accuracy)])}
          />
        </section>
      )}
      {t && c.evaluation?.compared_models && (
        <section className="panel">
          <h2>Each model and the weighted vote</h2>
          <MetricTable
            head={["Model", "Vote weight", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Malignant found"]}
            rows={[
              ...Object.entries(c.evaluation.compared_models).map(([k, v]) => [
                names[k] || k,
                pct(members.find((m) => m.architecture === k).weight, 0),
                f3(v.test_accuracy),
                f3(v.test_macro_precision),
                f3(v.test_macro_recall),
                f3(v.test_macro_f1),
                f3(v.test_macro_roc_auc),
                f3(v.test_malignant_sensitivity),
              ]),
              [
                "Weighted vote (used)",
                "100%",
                f3(t.accuracy),
                f3(t.macro_precision),
                f3(t.macro_recall),
                f3(t.macro_f1),
                f3(t.macro_roc_auc_ovr),
                f3(t.malignant_vs_rest.sensitivity),
              ],
            ]}
          />
          <p className="muted">
            With only {t.n} test images, small differences do not show that one row is better than another.
          </p>
          {cv && (
            <>
              <h3>Cross-validation on {cv.n} development images</h3>
              <p className="muted">
                Every image was scored by models that had not seen it (5 folds). The vote weights, the calibration and the
                limit were chosen with these results, before the test images were used.
              </p>
              <MetricTable
                head={["Model", "Accuracy", "F1", "ROC-AUC", "Malignant found"]}
                rows={[...Object.entries(cv.models).map(([k, v]) => [names[k] || k, v]), ["Weighted vote", cv.vote]].map(
                  ([k, v]) => [k, f3(v.accuracy), f3(v.macro_f1), f3(v.macro_auc), f3(v.malignant_sensitivity)],
                )}
              />
            </>
          )}
        </section>
      )}
      {loc && (
        <section className="panel">
          <h2>Explanation quality</h2>
          <p className="muted">
            Compared with lesion outlines drawn by experts. The baseline is a spot in the centre of the image that
            ignores the picture; a useful heatmap must beat it.
          </p>
          <MetricTable
            head={["Heatmap", "Peak on the lesion", "Heat inside the lesion", "Overlap (IoU)"]}
            rows={[
              ["All models together", loc.ensemble],
              ["Centre baseline", loc.center],
            ].map(([k, v]) => [k, pct(v.pointing_game), f3(v.energy_inside), f3(v.iou)])}
          />
          {blur && (
            <p>
              Blurring the highlighted area lowered the chance of the result by{" "}
              {(blur.mean_drop_highlighted * 100).toFixed(1)} percentage points on average. Blurring an area of the
              same shape elsewhere lowered it by {(blur.mean_drop_same_shape_elsewhere * 100).toFixed(1)} points.
              {blur.difference_ci95[0] > 0
                ? " So on average the models do rely on the highlighted area."
                : " So the highlighted area was not clearly more important than other areas."}
            </p>
          )}
          {outline && (
            <p>
              Our own model’s lesion outline overlaps the expert outline with an average Dice score of{" "}
              {f3(outline.test.mean_dice)} on {outline.test.lesion_images} test images (1 = perfect, 0 = no overlap). On{" "}
              {outline.test.normal_images_with_a_false_outline} of {outline.test.normal_images} normal images it drew an
              outline although there is no lesion, so an outline is not proof of a lesion.
            </p>
          )}
          <p className="muted">{c.xai.caveat}</p>
        </section>
      )}
      <section className="panel">
        <h2>Model files</h2>
        <MetricTable
          head={["Model", "Parameters", "Heatmap method", "File", "SHA-256"]}
          rows={members.map((m) => [
            m.name,
            m.total_parameters.toLocaleString(),
            METHOD_NAMES[m.xai_method] || m.xai_method,
            <code>{m.checkpoint.path}</code>,
            <code>{m.checkpoint.sha256.slice(0, 16)}…</code>,
          ])}
        />
      </section>
      <section className="panel">
        <h2>Limitations</h2>
        <ul>
          {(c.limitations || []).map((l) => (
            <li key={l}>{l}</li>
          ))}
        </ul>
        {c.previous_candidate && (
          <p className="muted">
            Earlier candidate: {c.previous_candidate.name} — status {c.previous_candidate.status}; it is not
            used.
          </p>
        )}
      </section>
    </>
  );
}
function AdminUsers() {
  const [users, U] = useState([]),
    [err, E] = useState("");
  async function load() {
    try {
      U((await api.get("/admin/users")).data);
    } catch (x) {
      E(messageOf(x));
    }
  }
  useEffect(() => {
    load();
  }, []);
  async function change(id, patch) {
    try {
      await api.patch(`/admin/users/${id}`, patch);
      await load();
    } catch (x) {
      E(messageOf(x));
    }
  }
  return (
    <>
      <Heading eyebrow="ADMINISTRATION" title="User management">
        Role and account status changes are enforced by the API.
      </Heading>
      {err && <Banner tone="error">{err}</Banner>}
      <section className="panel">
        <table>
          <thead>
            <tr>
              <th>Name</th>
              <th>Email</th>
              <th>Role</th>
              <th>Active</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            {users.map((u) => (
              <tr key={u.id}>
                <td>{u.full_name}</td>
                <td>{u.email}</td>
                <td>{u.role}</td>
                <td>{u.is_active ? "Yes" : "No"}</td>
                <td>
                  <select value={u.role} onChange={(e) => change(u.id, { role: e.target.value })}>
                    <option value="researcher">Researcher</option>
                    <option value="admin">Admin</option>
                  </select>{" "}
                  <button onClick={() => change(u.id, { is_active: !u.is_active })}>
                    {u.is_active ? "Deactivate" : "Activate"}
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </>
  );
}
function AdminAudit() {
  const [rows, R] = useState([]),
    [err, E] = useState("");
  useEffect(() => {
    api
      .get("/admin/audit-logs")
      .then((r) => R(r.data))
      .catch((x) => E(messageOf(x)));
  }, []);
  return (
    <>
      <Heading eyebrow="ADMINISTRATION" title="Audit logs">
        Recorded authentication and record/report changes.
      </Heading>
      {err && <Banner tone="error">{err}</Banner>}
      <section className="panel">
        {rows.length ? (
          <table>
            <thead>
              <tr>
                <th>Time</th>
                <th>User</th>
                <th>Action</th>
                <th>Resource</th>
                <th>ID</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((x) => (
                <tr key={x.id}>
                  <td>{new Date(x.created_at).toLocaleString()}</td>
                  <td>{x.user_id ?? "—"}</td>
                  <td>{x.action}</td>
                  <td>{x.resource_type}</td>
                  <td>{x.resource_id ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <div className="empty">No audit events available.</div>
        )}
      </section>
    </>
  );
}
function Landing() {
  return (
    <div className="landing">
      <header className="landing-nav">
        <Link className="brand" to="/">
          <b>BC</b>
          <span>
            Breast AI<small>Research workspace</small>
          </span>
        </Link>
        <div>
          <Link to="/login">Sign in</Link>
          <Link className="primary linkbtn" to="/register">
            Create account
          </Link>
        </div>
      </header>
      <main>
        <section className="hero">
          <div>
            <span className="eyebrow">BREAST IMAGING RESEARCH</span>
            <h1>Organize imaging research with care and clarity.</h1>
            <p>
              Manage de-identified patient records, classify breast ultrasound images as normal, benign or
              malignant, and see why with heatmaps and reference images.
            </p>
            <div className="actions">
              <Link className="primary linkbtn" to="/register">
                Get started
              </Link>
              <Link className="secondary linkbtn" to="/login">
                Sign in
              </Link>
            </div>
          </div>
          <div className="hero-card">
            <span>Explainable AI</span>
            <strong>Five models, one careful answer</strong>
            <p>Every result shows the votes, the chances, a heatmap, the reasons and similar reference images. Unclear cases are called inconclusive.</p>
            <small>Research use only · Not a diagnostic tool</small>
          </div>
        </section>
        <section className="landing-features">
          <article>
            <b>1</b>
            <h2>Create a record</h2>
            <p>Keep patient information de-identified and organized.</p>
          </article>
          <article>
            <b>2</b>
            <h2>Analyse an image</h2>
            <p>
              Upload one or more PNG or JPEG ultrasound images, get an explained result, and compare it with an earlier scan.
            </p>
          </article>
          <article>
            <b>3</b>
            <h2>Review responsibly</h2>
            <p>
              Check the votes, the heatmap and the reference images. Results are for research, not diagnosis.
            </p>
          </article>
        </section>
      </main>
    </div>
  );
}
export default function App() {
  const [user, U] = useState(null);
  useEffect(() => {
    const expired = () => U(null);
    window.addEventListener("auth-expired", expired);
    return () => window.removeEventListener("auth-expired", expired);
  }, []);
  function setSession(next, token) {
    setToken(token);
    U(next);
  }
  async function logout() {
    try {
      await api.post("/auth/logout");
    } catch {}
    setToken(null);
    U(null);
  }
  return (
    <Auth.Provider value={{ user, setSession, logout }}>
      <Routes>
        <Route path="/" element={<Landing />} />
        <Route path="/about" element={<Landing />} />
        <Route path="/login" element={<Login />} />
        <Route path="/register" element={<Register />} />
        <Route
          path="*"
          element={
            <Protected>
              <AppLayout>
                <Routes>
                  <Route path="/dashboard" element={<Dashboard />} />
                  <Route path="/patients" element={<PatientList />} />
                  <Route path="/patients/new" element={<PatientForm />} />
                  <Route path="/patients/:id" element={<PatientProfile />} />
                  <Route path="/patients/:id/edit" element={<PatientForm />} />
                  <Route path="/patients/:id/compare" element={<Compare />} />
                  <Route path="/analysis/new" element={<NewAnalysis />} />
                  <Route path="/analysis/:id" element={<Result />} />
                  <Route path="/analysis/:id/explanation" element={<Result />} />
                  <Route path="/history" element={<PredictionHistory />} />
                  <Route path="/reports" element={<Reports />} />
                  <Route path="/references" element={<References />} />
                  <Route path="/profile" element={<Profile />} />
                  <Route path="/model" element={<Model />} />
                  <Route path="/admin/users" element={<AdminUsers />} />
                  <Route path="/admin/audit" element={<AdminAudit />} />
                  <Route path="*" element={<Navigate to="/dashboard" replace />} />
                </Routes>
              </AppLayout>
            </Protected>
          }
        />
      </Routes>
    </Auth.Provider>
  );
}
