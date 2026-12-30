"use client";
import { useEffect, useState, type FormEvent } from "react";
export async function send(tag: string, body: object) {
  const response = await fetch("/api/workspace", {
    method: "POST",
    cache: "no-store",
    keepalive: "action" in body && body.action === "logout",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...body, tag }),
  });
  if (!response.ok) throw Error(String(response.status));
  return response.json();
}
type Row = { id: string; [key: string]: string | boolean | number };
type Cursor = { created_at: string; id: string };
type Result = { rows: Row[]; total: number; cursor?: Cursor };
const resources = [
  "employees",
  "knowledge",
  "leads",
  "tasks",
  "plans",
  "history",
  "alerts",
];
const forms = [
  "name role language secondary_language personality communication_tone voice_preference responsibilities behavioral_rules system_prompt description",
  "title category language content source",
  "name email phone company notes",
  "title follow_up_type due_at description",
  "name channel segment scheduled_at",
];
const choices: Record<string, string[]> = {
  language: ["te", "hi", "en"],
  secondary_language: ["", "en", "hi", "te"],
  voice_preference: ["unassigned", "kavitha"],
  category: "general course fees admission schedule faq policy contact".split(
    " ",
  ),
  channel: ["email", "whatsapp", "call"],
  segment: ["new", "contacted", "qualified"],
  follow_up_type: ["task", "call", "meeting", "email"],
};
const stages: Record<string, string[]> = {
  new: ["contacted", "lost"],
  contacted: ["qualified", "converted", "lost"],
  qualified: ["contacted", "converted", "lost"],
  lost: ["new", "contacted"],
};
const display: Record<string, string> = {
  te: "Telugu",
  hi: "Hindi",
  en: "English",
  whatsapp: "WhatsApp",
  system_prompt: "Instructions (leave blank to keep existing)",
  reference: "Consent evidence reference",
  voice_preference: "Preferred voice",
  text: "Example message",
};
function title(key: string) {
  return (
    display[key] ??
    key.charAt(0).toUpperCase() + key.slice(1).replaceAll("_", " ")
  );
}
function message(e: unknown) {
  const code = e instanceof Error ? e.message : "";
  return code === "401"
    ? "Session ended. Sign in again."
    : code === "409"
      ? "Conflict. Check for an existing contact or a blocked permission."
      : code === "422" || code === "400"
        ? "Check required fields, contact details, dates and allowed changes."
        : code === "403"
          ? "Access denied."
          : "Could not confirm the result. Refresh the list before retrying.";
}
export function Studio({
  index,
  tag,
  login,
}: {
  index: number;
  tag?: string;
  login: () => void;
}) {
  const resource = resources[index];
  const [result, setResult] = useState<Result>();
  const [version, reload] = useState(0);
  const [page, turn] = useState(1);
  const [cursors, move] = useState<Cursor[]>([]);
  const [staff, setStaff] = useState<Row[]>([]);
  const [employee, choose] = useState("");
  const [mode, change] = useState("");
  const [record, select] = useState<Row>();
  const [csv, upload] = useState("");
  const [checked, verify] = useState("");
  const [busy, wait] = useState(false);
  const [notice, tell] = useState("");
  const [error, fail] = useState("");
  const [filter, search] = useState("");
  function edit(action: string, row?: Row) {
    change(action);
    select(row);
    tell("");
    verify("");
    upload("");
  }
  useEffect(() => {
    if (!tag) return;
    let active = true;
    async function load(key: string) {
      if (resource === "history" && !employee) {
        const employees = await send(key, {
          resource: "employees",
          action: "list",
        });
        if (active) {
          setStaff(employees.rows);
          choose(employees.rows[0]?.id ?? "");
          if (!employees.rows.length) setResult({ rows: [], total: 0 });
        }
        return;
      }
      const update = await send(key, {
        resource,
        action: "list",
        employee,
        page,
        cursor: cursors.at(-1),
      });
      if (active) {
        setResult(update);
        fail("");
      }
    }
    load(tag).catch((e) => {
      if (active) fail(message(e));
    });
    return () => {
      active = false;
    };
  }, [tag, resource, employee, page, version, cursors]);
  async function run(
    action: string,
    row?: Row,
    data: Record<string, unknown> = {},
  ) {
    if (!tag || busy) return;
    wait(true);
    tell("");
    try {
      const task = action === "escalate" || action === "follow";
      const response = await send(tag, {
        resource: task ? "tasks" : resource,
        action: task ? "create" : action,
        id: row?.id,
        data,
        employee,
      });
      if (action === "preview") {
        tell(
          "Detected intent · " +
            response.intent +
            " · " +
            (response.match
              ? "Knowledge match · " + response.match
              : "No active knowledge match"),
        );
        return;
      }
      if (action === "import" && !data.commit) {
        verify(csv);
        tell(response.count + " valid contacts. Review before importing.");
        return;
      }
      edit("");
      tell(
        action === "import"
          ? response.count + " leads imported."
          : task
            ? "Follow-up created."
            : "Saved.",
      );
      reload((x) => x + 1);
      window.dispatchEvent(new Event("workspace-change"));
    } catch (e) {
      tell(message(e));
    } finally {
      wait(false);
    }
  }
  function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const values: Record<string, unknown> = {};
    for (const [k, v] of new FormData(event.currentTarget)) {
      const value = String(v).trim();
      if (!value) {
        if (mode === "edit" && record?.[k] && k !== "system_prompt")
          values[k] = null;
        continue;
      }
      values[k] = k.endsWith("_at") ? new Date(value).toISOString() : value;
    }
    if (mode === "follow") values.lead_id = record?.id;
    if (mode === "escalate") {
      values.lead_id = record?.id;
      values.follow_up_type = "task";
    }
    void run(mode, record, values);
  }
  const fields =
    mode === "follow"
      ? forms[3]
      : mode === "permission"
        ? "channel reference"
        : mode === "escalate"
          ? "title due_at description"
          : mode === "preview"
            ? "text"
            : forms[index];
  const heading = ["Employee", "Entry", "Lead", "Follow-up", "Plan"][index];
  const rows = result?.rows.filter((r) =>
    [r.title, r.name, r.status, r.email, r.phone, r.channel, r.message]
      .join(" ")
      .toLowerCase()
      .includes(filter.trim().toLowerCase()),
  );
  const next = result?.cursor;
  if (!tag)
    return (
      <section className="card studio">
        <h2>Administrator sign-in required</h2>
        <p>
          Use your local account to see organization records and make changes.
          The preview has no access to customer data.
        </p>
        <button className="primary" onClick={login}>
          Sign in to workspace
        </button>
      </section>
    );
  return (
    <section className="card studio">
      <div className="actions">
        {index === 3 && <span>Create follow-ups from Leads.</span>}
        {index < 5 && index !== 3 && (
          <button className="primary" onClick={() => edit("create")}>
            Add {heading.toLowerCase()}
          </button>
        )}
        {index === 0 && (
          <button onClick={() => edit("preview")}>Test intent</button>
        )}
        {index === 2 && (
          <button onClick={() => edit("import")}>Import CSV</button>
        )}
        {index === 5 && (
          <select
            aria-label="Employee"
            value={employee}
            onChange={(e) => {
              choose(e.target.value);
              move([]);
              setResult(undefined);
            }}
          >
            {staff.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>
        )}
        <button onClick={() => reload((x) => x + 1)}>Refresh</button>
        <input
          type="search"
          aria-label="Find on this page"
          placeholder="Find on this page"
          value={filter}
          onChange={(e) => search(e.target.value)}
        />
      </div>
      {error && <p role="alert">{error}</p>}
      {notice && <p role="status">{notice}</p>}
      {mode === "import" ? (
        <div className="editor">
          <h2>Import up to 100 leads</h2>
          <p>
            UTF-8 CSV with name and at least one of email or phone. Company is
            optional. Permission starts as unknown.
          </p>
          <input
            aria-label="CSV file"
            type="file"
            accept=".csv"
            onChange={async (e) => {
              const file = e.target.files?.[0];
              verify("");
              upload("");
              tell("");
              if (file && file.size <= 60000) upload(await file.text());
              else tell("Choose a CSV up to 60 KB.");
            }}
          />
          <textarea aria-label="CSV preview" readOnly value={csv} />
          <div className="actions">
            <button
              className="primary"
              disabled={busy || !csv}
              onClick={() =>
                run("import", undefined, { text: csv, commit: checked === csv })
              }
            >
              {csv && checked === csv ? "Confirm import" : "Validate CSV"}
            </button>
            <button onClick={() => edit("")}>Close</button>
          </div>
        </div>
      ) : (
        mode && (
          <form className="editor" key={mode + record?.id} onSubmit={save}>
            <h2>
              {mode === "follow"
                ? "Schedule follow-up"
                : mode === "escalate"
                  ? "Request human review"
                  : mode === "preview"
                    ? "Classify a sample message"
                    : mode === "permission"
                      ? "Contact permission"
                      : title(mode) + " " + heading.toLowerCase()}{" "}
              {record?.name}
            </h2>
            {mode === "permission" && (
              <p>
                Each change replaces the previous channel. Blocking is permanent
                here. Use an evidence ID without personal details.
              </p>
            )}
            {mode === "preview" && (
              <p>
                Checks intent and shared knowledge locally. No employee response
                or audio is generated.
              </p>
            )}
            <div className="fields">
              {fields.split(" ").map((k) => {
                const options =
                  k === "channel" && mode === "permission"
                    ? ["unknown", "blocked", "call", "email", "whatsapp"]
                    : choices[k];
                const props = {
                  name: k,
                  required: [
                    "name",
                    "role",
                    "title",
                    "content",
                    "due_at",
                    "scheduled_at",
                    "text",
                  ].includes(k),
                  defaultValue: String(
                    mode === "edit"
                      ? (record?.[k] ?? options?.[0] ?? "")
                      : mode === "escalate" && k === "title"
                        ? "Human review"
                        : (options?.[0] ?? ""),
                  ),
                };
                return (
                  <label key={k}>
                    {title(k)}
                    {options ? (
                      <select {...props}>
                        {options.map((x) => (
                          <option value={x} key={x}>
                            {title(x) || "None"}
                          </option>
                        ))}
                      </select>
                    ) : [
                        "responsibilities",
                        "system_prompt",
                        "description",
                        "content",
                        "notes",
                        "text",
                        "behavioral_rules",
                      ].includes(k) ? (
                      <textarea {...props} />
                    ) : (
                      <input
                        {...props}
                        type={
                          k.endsWith("_at")
                            ? "datetime-local"
                            : k === "email"
                              ? "email"
                              : "text"
                        }
                      />
                    )}
                  </label>
                );
              })}
            </div>
            <div className="actions">
              <button disabled={busy} className="primary">
                {mode === "preview" ? "Check intent" : "Save"}
              </button>
              <button type="button" onClick={() => edit("")}>
                Close
              </button>
            </div>
          </form>
        )
      )}

      {!result && !error && <p>Loading records…</p>}
      {rows?.length === 0 && (
        <p>{filter ? "No matching records here." : "No records yet."}</p>
      )}
      {rows?.map((row) => {
        const status = String(row.status);
        const actions = [
          status === "active"
            ? ["pause"]
            : status === "paused"
              ? ["reactivate"]
              : ["activate"],
          status === "archived"
            ? ["restore"]
            : status === "active"
              ? ["archive"]
              : ["activate", "archive"],
          [],
          status === "pending" ? ["complete", "cancel"] : [],
          row.cancelled ? [] : ["cancel"],
          ["summary"],
          row.is_read ? [] : ["read"],
        ][index];
        return (
          <article key={row.id}>
            <h2>{row.name || row.title || row.channel || "Conversation"}</h2>
            <p>
              {[
                row.role,
                row.language,
                row.voice_preference,
                row.status,
                row.company,
                row.email,
                row.phone,
                row.follow_up_type,
                row.category,
                index === 2
                  ? "Score " +
                    row.score +
                    " · " +
                    row.score_category +
                    " · Permission " +
                    row.contact_permission
                  : "",
                index === 4
                  ? [
                      row.channel,
                      row.segment,
                      row.cancelled ? "Cancelled" : row.eligible + " eligible",
                    ].join(" · ")
                  : "",
                index === 6 ? (row.is_read ? "Read" : "Unread") : "",
                row.scheduled_at || row.due_at || row.created_at
                  ? new Date(
                      String(row.scheduled_at || row.due_at || row.created_at),
                    ).toLocaleString()
                  : "",
              ]
                .filter(Boolean)
                .join(" · ")}
            </p>
            <p>
              {row.notes ||
                row.description ||
                row.content ||
                row.message ||
                row.summary}
            </p>
            <div className="actions">
              {index < 3 && (
                <button onClick={() => edit("edit", row)}>Edit</button>
              )}
              {index === 2 && (
                <>
                  {row.contact_permission !== "blocked" && (
                    <button onClick={() => edit("permission", row)}>
                      Permission
                    </button>
                  )}
                  <button onClick={() => edit("follow", row)}>Follow up</button>
                  <button onClick={() => edit("escalate", row)}>
                    Human review
                  </button>
                  {stages[status]?.map((stage) => (
                    <button
                      disabled={busy}
                      key={stage}
                      onClick={() => run("edit", row, { status: stage })}
                    >
                      Move to {stage}
                    </button>
                  ))}
                </>
              )}
              {actions.map((action) => (
                <button
                  disabled={busy}
                  key={action}
                  onClick={() => run(action, row)}
                >
                  {action === "read"
                    ? "Mark read"
                    : action === "summary"
                      ? "Create summary"
                      : title(action)}
                </button>
              ))}
            </div>
          </article>
        );
      })}
      <div className="actions">
        {(page > 1 || cursors.length > 0) && (
          <button
            onClick={() => {
              edit("");
              search("");
              if (index === 5) move(cursors.slice(0, -1));
              else turn(page - 1);
            }}
          >
            Previous
          </button>
        )}
        {result && (
          <small>
            {index === 5
              ? "Page " + (cursors.length + 1)
              : result.total + " records"}
          </small>
        )}
        {(next ||
          (index !== 0 &&
            index !== 5 &&
            result &&
            page * 20 < result.total)) && (
          <button
            onClick={() => {
              edit("");
              search("");
              if (next) move([...cursors, next]);
              else turn(page + 1);
            }}
          >
            Next
          </button>
        )}
      </div>
    </section>
  );
}
