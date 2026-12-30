"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";
import { Icon, Portrait, Waves, type Glyph } from "./art";

import { Studio, send } from "./studio";
const nav = [
  ["Overview", "overview"],
  ["AI employees", "people"],
  ["Analytics", "chart"],
  ["System status", "pulse"],
  ["Employee studio", "wave"],
  ["Knowledge", "stack"],
  ["Leads", "target"],
  ["Follow-ups", "calendar"],
  ["Campaigns", "clock"],
  ["Conversations", "people"],
  ["Notifications", "info"],
] as const;
type Person = {
  name: string;
  role: string;
  language: string;
  tasks: number;
  status: string;
};
type Totals = {
  total: number;
  completed: number;
  pending: number;
  running: number;
  failed: number;
};
type Snapshot = {
  tag?: string;
  expires?: number;
  name: string;
  people: Person[];
  totals: Totals;
};
const sample: Snapshot = {
  name: "Demo workspace",
  people: [
    {
      name: "Maya",
      role: "Admissions counselor",
      language: "Telugu · English",
      status: "active",
      tasks: 528,
    },
    {
      name: "Arjun",
      role: "Lead qualification",
      language: "Hindi · English",
      status: "active",
      tasks: 374,
    },
    {
      name: "Tara",
      role: "Student support",
      language: "Telugu · Hindi",
      status: "active",
      tasks: 248,
    },
    {
      name: "Kiran",
      role: "Follow-up coordinator",
      language: "English",
      status: "paused",
      tasks: 98,
    },
  ],
  totals: {
    total: 1248,
    completed: 1182,
    pending: 38,
    running: 16,
    failed: 12,
  },
};
const history = [
  76, 92, 67, 128, 105, 84, 73, 110, 102, 141, 130, 125, 105, 92, 105, 168, 120,
  149, 138, 170, 143, 135, 111, 124, 168, 139, 206, 162, 225, 224,
];
const fmt = (n: number) => n.toLocaleString("en-US");
const tones = ["#694be8", "#2385d3", "#0b9e80", "#e88731"];
const paths = [
  "0,26 11,25 24,18 34,21 44,13 55,15 66,6 76,11 90,4",
  "0,27 11,19 24,23 34,14 44,16 55,7 66,13 76,7 90,5",
  "0,26 12,22 23,12 36,18 49,11 60,15 74,6 82,9 90,3",
  "0,18 12,9 24,15 36,12 48,23 60,15 72,18 81,8 90,13",
];

function Metrics({ data, demo }: { data: Snapshot; demo: boolean }) {
  const t = data.totals;
  const values: [string, string, Glyph, string][] = [
    [
      "AI employees",
      fmt(data.people.length),
      "people",
      data.people.filter((p) => p.status === "active").length + " active",
    ],
    ["Total tasks", fmt(t.total), "stack", fmt(t.running) + " running"],
    [
      "Completed",
      fmt(t.completed),
      "check",
      t.total
        ? ((100 * t.completed) / t.total).toFixed(1) + "% of tasks"
        : "No tasks yet",
    ],
    ["Pending", fmt(t.pending), "clock", fmt(t.failed) + " failed"],
  ];
  return (
    <div className="metrics">
      {values.map(([label, value, icon, info], i) => (
        <div key={label} className="card metric" style={{ color: tones[i] }}>
          <div className="row">
            <span className="tile">
              <Icon name={icon} />
            </span>
            <span>{label}</span>
          </div>
          <strong>{value}</strong>
          <small>{info}</small>
          {demo && (
            <svg viewBox="0 0 90 35" aria-hidden>
              <defs>
                <linearGradient id={"spark" + i} x2="0" y2="1">
                  <stop stopColor="currentColor" stopOpacity=".22" />
                  <stop offset="1" stopColor="currentColor" stopOpacity="0" />
                </linearGradient>
              </defs>
              <polygon
                fill={`url(#spark${i})`}
                points={"0,35 " + paths[i] + " 90,35"}
              />
              <polyline
                fill="none"
                points={paths[i]}
                stroke="currentColor"
                strokeLinejoin="round"
                strokeWidth="2"
              />
            </svg>
          )}
        </div>
      ))}
    </div>
  );
}

function Activity({ data, demo }: { data: Snapshot; demo: boolean }) {
  const [days, setDays] = useState(7);
  const [point, setPoint] = useState<number | null>(null);
  const series = history.slice(-days);
  const t = data.totals;
  const rows: [string, number][] = [
    ["Completed", t.completed],
    ["Running", t.running],
    ["Pending", t.pending],
    ["Failed", t.failed],
  ];
  return (
    <section className="card activity">
      <div className="spread">
        <h2>{demo ? "Task activity" : "Task outcomes"}</h2>
        {demo && (
          <label className="period">
            <Icon name="calendar" size={15} />
            <select
              aria-label="Chart period"
              value={days}
              onChange={(e) => {
                setPoint(null);
                setDays(Number(e.target.value));
              }}
            >
              {[7, 14, 30].map((n) => (
                <option key={n} value={n}>
                  Last {n} days
                </option>
              ))}
            </select>
            <Icon name="down" size={14} />
          </label>
        )}
      </div>
      {demo ? (
        <>
          <div className="legend">
            <i />
            Total tasks <span>{fmt(series.reduce((a, b) => a + b, 0))}</span>
            {point !== null && (
              <b>
                Dec {point + 31 - days} · {series[point]} tasks
              </b>
            )}
          </div>
          <div className="plot">
            {[250, 200, 150, 100, 50, 0].map((n) => (
              <div key={n} className="tick">
                <span>{n}</span>
              </div>
            ))}
            <div className="bars">
              {series.map((v, i) => (
                <button
                  type="button"
                  key={i}
                  aria-label={`December ${i + 31 - days}, ${v} tasks`}
                  onFocus={() => setPoint(i)}
                  onBlur={() => setPoint(null)}
                  onMouseEnter={() => setPoint(i)}
                  onMouseLeave={() => setPoint(null)}
                  onClick={() => setPoint(i)}
                >
                  <span style={{ height: v / 2.5 + "%" }} />
                  {i % Math.ceil(days / 7) === 0 && (
                    <small>Dec {i + 31 - days}</small>
                  )}
                </button>
              ))}
            </div>
          </div>
        </>
      ) : (
        <div className="outcomes">
          {rows.map(([label, n], i) => (
            <div key={label}>
              <div className="spread">
                {label}
                <b>{fmt(n)}</b>
              </div>
              <meter
                min={0}
                max={t.total || 1}
                value={n}
                style={{ accentColor: tones[i] }}
                aria-label={label}
              />
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

export default function Home() {
  const [page, go] = useState(0);
  const [account, setAccount] = useState<Snapshot | null>(null);
  const [health, setHealth] = useState("Checking");
  const [menu, setMenu] = useState(false);
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState("all");
  const [selected, select] = useState<number | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  const data = account ?? sample;
  const demo = !account;
  function check() {
    fetch("/api/workspace", { cache: "no-store" })
      .then((r) => setHealth(r.ok ? "Connected" : "Offline"))
      .catch(() => setHealth("Offline"));
  }
  useEffect(() => {
    check();
  }, []);
  const tag = account?.tag,
    expires = account?.expires;
  function logout() {
    if (tag) void send(tag, { action: "logout" }).catch(() => {});
    setAccount(null);
    select(null);
    navigate(0);
  }
  useEffect(() => {
    if (!tag || !expires) return;
    const expire = () => {
      dialog.current?.close();
      setAccount(null);
      go(0);
      setSearch("");
      setFilter("all");
      select(null);
    };
    const timeout = setTimeout(expire, Math.max(0, expires - Date.now()));
    let active = true;
    const refresh = async () => {
      try {
        const result = await send(tag, { action: "refresh" });
        if (active) {
          setAccount((previous) => (previous?.tag === tag ? result : previous));
          setHealth("Connected");
        }
      } catch (e) {
        if (active) {
          if (e instanceof Error && e.message === "401") expire();
          else setHealth("Offline");
        }
      }
    };
    const interval = setInterval(refresh, 30000);
    window.addEventListener("workspace-change", refresh);
    const leave = () => {
      void send(tag, { action: "logout" }).catch(() => {});
      expire();
    };
    window.addEventListener("pagehide", leave);
    return () => {
      clearTimeout(timeout);
      active = false;
      clearInterval(interval);
      window.removeEventListener("workspace-change", refresh);
      window.removeEventListener("pagehide", leave);
    };
  }, [tag, expires]);
  function navigate(i: number) {
    go(i);
    setMenu(false);
    setSearch("");
    setFilter("all");
    window.scrollTo(0, 0);
  }
  function open(index: number | null) {
    select(index);
    setError("");
    dialog.current?.showModal();
  }
  async function login(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = e.currentTarget;
    const values = new FormData(form);
    setBusy(true);
    setError("");
    try {
      const res = await fetch("/api/workspace", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(Object.fromEntries(values)),
      });
      if (!res.ok) {
        setError(
          res.status === 401
            ? "Check your email and password."
            : res.status === 403
              ? "Administrator access is required."
              : res.status === 429
                ? "Please wait before trying again."
                : "Cannot reach the local MADHU API. Check System status.",
        );
        return;
      }
      const snapshot = await res.json();
      form.reset();
      setAccount(snapshot);
      setHealth("Connected");
      navigate(0);
      dialog.current?.close();
    } catch {
      setError("Connection failed. Please try again.");
    } finally {
      setBusy(false);
    }
  }
  const person = selected === null ? null : data.people[selected];
  const listed = data.people
    .map((p, i) => ({ ...p, i }))
    .filter(
      (p) =>
        [p.name, p.role, p.language]
          .join(" ")
          .toLowerCase()
          .includes(search.trim().toLowerCase()) &&
        (filter === "all" || filter === p.status),
    );
  return (
    <div className="shell">
      {menu && (
        <button
          aria-label="Close navigation"
          className="shade"
          onClick={() => setMenu(false)}
        />
      )}
      <aside className={menu ? "open" : ""}>
        <div className="brand">
          <span className="logo">
            <Icon name="wave" size={27} />
          </span>
          MADHU
        </div>
        <div className="workspace">
          <span className="square">
            <Icon name="stack" />
          </span>
          <div>
            <b>{data.name}</b>
            <small>{demo ? "Sample data" : "Admin session"}</small>
          </div>
        </div>
        <div className="caption">Workspace</div>
        <nav>
          {nav.map(([label, icon], i) => (
            <button
              key={label}
              aria-current={page === i ? "page" : undefined}
              onClick={() => navigate(i)}
            >
              <Icon name={icon} />
              {label}
            </button>
          ))}
        </nav>
        <div className="foot">
          <button onClick={() => navigate(3)}>
            <Icon name="lock" size={17} />
            {demo ? "Preview mode" : "Local admin"}
          </button>
          <button
            className="profile"
            onClick={() => {
              if (demo) open(null);
              else logout();
            }}
          >
            <span className="circle">{demo ? "D" : data.name.charAt(0)}</span>
            <span>
              {demo ? "Demo user" : data.name}
              <small>{demo ? "Sign in to workspace" : "Sign out"}</small>
            </span>
            <Icon name="login" />
          </button>
        </div>
      </aside>
      <div className="main">
        <header>
          <div className="row">
            <button
              className="mobile"
              aria-label="Open navigation"
              onClick={() => setMenu(true)}
            >
              <Icon name="menu" />
            </button>
            <span className="crumb">Workspace</span>
            <span className="crumb">
              <Icon name="next" size={14} />
            </span>
            <b>{nav[page][0]}</b>
          </div>
          <div className="row">
            <span className="badge">
              {demo ? "Demo data" : "Admin session"}
            </span>
            <button
              className="primary"
              onClick={() => {
                if (demo) open(null);
                else logout();
              }}
            >
              {demo ? "Sign in" : "Sign out"}
              <Icon name="login" size={16} />
            </button>
          </div>
        </header>
        <main>
          {page === 0 ? (
            <section className="hero">
              <Waves />
              <div className="copy">
                <span className="eyebrow">
                  <Icon name="wave" size={17} /> AI WORKFORCE
                </span>
                <h1>Workforce overview</h1>
                <p>
                  {demo
                    ? "Explore your AI team and track task performance."
                    : "Review your organization’s latest activity snapshot."}
                </p>
                <button onClick={() => navigate(1)}>
                  View AI employees <Icon name="right" size={17} />
                </button>
              </div>
            </section>
          ) : (
            <div className="intro">
              <h1>{nav[page][0]}</h1>
              <p>
                {
                  [
                    "",
                    "Explore roles, languages and task counts.",
                    "Review task volume and outcomes.",
                    "Check your local workspace connection.",
                    "Configure employees and test message intent. Voice preferences do not enable calls.",
                    "Manage shared answers for your organization.",
                    "Track qualification, contact details and permissions.",
                    "Plan internal work and human review. No messages are sent.",
                    "Estimate eligible contacts by channel. Plans never send or dial.",
                    "Review saved conversations and create summaries.",
                    "Review workspace updates and mark them as read.",
                  ][page]
                }
              </p>
            </div>
          )}
          {page >= 4 && (
            <Studio
              key={page + (tag ?? "demo")}
              index={page - 4}
              tag={tag}
              login={() => open(null)}
            />
          )}
          {page === 1 && (
            <button className="primary" onClick={() => navigate(4)}>
              Open employee studio
            </button>
          )}
          {(page === 0 || page === 2) && <Metrics data={data} demo={demo} />}
          <div className={page === 0 ? "grid" : "single"}>
            {(page === 0 || page === 2) && <Activity data={data} demo={demo} />}
            {(page === 0 || page === 1) && (
              <section className="card team">
                <div className="spread">
                  <h2>{page === 0 ? "AI employees" : "Team directory"}</h2>
                  {page === 0 ? (
                    <button className="link" onClick={() => navigate(1)}>
                      View all <Icon name="right" size={15} />
                    </button>
                  ) : (
                    <b>{listed.length} results</b>
                  )}
                </div>
                {page === 1 && (
                  <div className="filters">
                    <label>
                      <Icon name="search" />
                      <input
                        placeholder="Search name, role or language"
                        value={search}
                        aria-label="Search employees"
                        onChange={(e) => setSearch(e.target.value)}
                      />
                    </label>
                    <select
                      aria-label="Status"
                      value={filter}
                      onChange={(e) => setFilter(e.target.value)}
                    >
                      <option value="all">All statuses</option>
                      {Array.from(
                        new Set(data.people.map((p) => p.status)),
                      ).map((s) => (
                        <option key={s}>{s}</option>
                      ))}
                    </select>
                  </div>
                )}
                {listed.slice(0, page === 0 ? 4 : undefined).map((p) => (
                  <button
                    className="employee"
                    key={p.i}
                    onClick={() => open(p.i)}
                  >
                    {demo ? (
                      <Portrait index={p.i} />
                    ) : (
                      <span className="circle">{p.name.charAt(0)}</span>
                    )}
                    <span className="person">
                      <b>{p.name}</b>
                      <small>{p.role}</small>
                    </span>
                    {page === 1 && (
                      <span className="extra">
                        {fmt(p.tasks)} tasks · {p.language}
                      </span>
                    )}
                    <span
                      className={
                        "status " + (p.status === "active" ? "active" : "")
                      }
                    >
                      {p.status}
                    </span>
                    <Icon name="next" size={15} />
                  </button>
                ))}
                {!listed.length && (
                  <p className="empty">
                    {data.people.length
                      ? "No matching employees. Try another name or status."
                      : "No AI employees in this workspace yet."}
                  </p>
                )}
              </section>
            )}
            {page === 3 && (
              <section className="card system">
                <div className="spread">
                  <h2>MADHU API</h2>
                  <button
                    className="link"
                    onClick={() => {
                      setHealth("Checking");
                      check();
                    }}
                  >
                    <Icon name="refresh" size={16} />
                    Check again
                  </button>
                </div>
                <p>Connection · {health}</p>
                <p>
                  {demo
                    ? "This preview uses fictional employees and tasks."
                    : "Your session ends after 15 minutes or on refresh."}
                </p>
                <p>
                  Phone calls, microphone access and worker controls are
                  unavailable from this dashboard.
                </p>
              </section>
            )}
          </div>
          <footer>
            <Icon name="info" size={15} />
            {demo
              ? "Demo workspace · All figures and employees are illustrative."
              : "Admin session · Activity refreshes every 30 seconds."}
          </footer>
        </main>
      </div>
      <dialog
        ref={dialog}
        aria-labelledby="modalTitle"
        onCancel={(e) => {
          if (busy) e.preventDefault();
        }}
        onClose={() => {
          dialog.current?.querySelector("form")?.reset();
          select(null);
        }}
      >
        <button
          className="dismiss"
          aria-label="Close"
          disabled={busy}
          onClick={() => dialog.current?.close()}
        >
          <Icon name="close" />
        </button>
        {person && selected !== null ? (
          <div className="details">
            {demo ? <Portrait index={selected} /> : <Icon name="people" />}
            <h2 id="modalTitle">{person.name}</h2>
            <p>{person.role}</p>
            {[
              ["Languages", person.language],
              ["Tasks", fmt(person.tasks)],
              ["Status", person.status],
            ].map(([k, v]) => (
              <div className="spread" key={k}>
                {k}
                <b>{v}</b>
              </div>
            ))}
          </div>
        ) : (
          <form onSubmit={login} method="post">
            <span className="logo">
              <Icon name="wave" size={27} />
            </span>
            <h2 id="modalTitle">Sign in to MADHU</h2>
            <p>
              Use your workspace administrator account to manage records for 15
              minutes.
            </p>
            <label>
              Email address
              <input
                name="email"
                type="email"
                autoComplete="username"
                required
                maxLength={254}
              />
            </label>
            <label>
              Password
              <input
                name="password"
                type="password"
                autoComplete="current-password"
                required
                maxLength={512}
              />
            </label>
            {error && <p role="alert">{error}</p>}
            <button className="primary" disabled={busy}>
              {busy ? "Signing in…" : "Sign in"} <Icon name="right" size={16} />
            </button>
          </form>
        )}
      </dialog>
    </div>
  );
}
