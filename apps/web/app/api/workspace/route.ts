import { NextRequest, NextResponse } from "next/server";

const api = "http://127.0.0.1:8000/api";
const headers = {
  "Cache-Control": "private, no-store",
  "X-Content-Type-Options": "nosniff",
};
const failure = (status: number) =>
  NextResponse.json({ ok: false }, { status, headers });
const uuid = /^[\da-f]{8}-(?:[\da-f]{4}-){3}[\da-f]{12}$/i;

function count(n: unknown): number {
  if (typeof n !== "number" || !Number.isSafeInteger(n) || n < 0) throw Error();
  return n;
}

function label(value: unknown) {
  if (typeof value !== "string" || !value.trim()) throw Error();
  return value.slice(0, 120);
}

type Session = {
  org: string;
  token: string;
  name: string;
  tag: string;
  expires: number;
  origin: string;
};
const sessions = new Map<string, Session>();
const cookie = "madhu_local";
const tables = new Map([
  [
    "employees",
    [
      "ai-employees",
      "employees",
      "name role language secondary_language description responsibilities personality system_prompt communication_tone behavioral_rules voice_preference",
      "activate pause reactivate",
    ],
  ],
  [
    "knowledge",
    [
      "knowledge-base",
      "entries",
      "title category content language source",
      "activate archive restore",
    ],
  ],
  ["leads", ["leads", "leads", "name phone email company notes status", ""]],
  [
    "tasks",
    [
      "follow-ups",
      "follow_ups",
      "lead_id title description follow_up_type due_at",
      "complete cancel",
    ],
  ],
  [
    "plans",
    ["workspace/plans", "plans", "name channel segment scheduled_at", "cancel"],
  ],
  ["alerts", ["notifications", "notifications", "", "read"]],
  ["history", ["", "conversations", "", "summary"]],
]);
const isId = (x: unknown) => typeof x === "string" && uuid.test(x);
type Command = {
  action: string;
  resource: string;
  id: string;
  employee: string;
  page: number;
  data: Record<string, unknown>;
  cursor?: { id: string; created_at: string };
};
async function command(input: Command, session: Session) {
  const { resource, action, id, employee, page = 1, data = {}, cursor } = input;
  const table = tables.get(resource);
  if (
    !table ||
    typeof action !== "string" ||
    !Number.isSafeInteger(page) ||
    page < 1 ||
    !data ||
    typeof data !== "object" ||
    Array.isArray(data)
  )
    return failure(400);
  const [base, key, fields, operations] = table;
  let path = base,
    method = "GET",
    allowed = fields;
  if (resource === "history") {
    if (!isId(employee)) return failure(400);
    path = "ai-employees/" + employee + "/conversations";
  }
  if (action === "list") {
    if (resource === "history") {
      path += "?limit=50";
      if (cursor) {
        if (!isId(cursor.id) || !Number.isFinite(Date.parse(cursor.created_at)))
          return failure(400);
        path +=
          "&cursor_id=" +
          cursor.id +
          "&cursor_created_at=" +
          encodeURIComponent(cursor.created_at);
      }
    } else if (resource !== "employees") path += "?limit=20&page=" + page;
  } else if (resource === "leads" && action === "import") {
    path = "workspace/import";
    allowed = "text commit";
    method = "POST";
  } else if (resource === "employees" && action === "preview") {
    path = "workspace/preview";
    allowed = "text";
    method = "POST";
  } else if (action === "create" && fields) {
    method = "POST";
  } else if (!isId(id)) return failure(400);
  else if (resource === "leads" && action === "permission") {
    path = "workspace/permissions/" + id;
    allowed = "channel reference";
    method = "PUT";
  } else if (
    action === "edit" &&
    ["employees", "knowledge", "leads"].includes(resource)
  ) {
    method = "PATCH";
    path += "/" + id;
  } else if (action && operations.split(" ").includes(action)) {
    allowed = "";
    method = ["employees", "knowledge", "history"].includes(resource)
      ? "POST"
      : "PATCH";
    path += "/" + id + "/" + action;
  } else return failure(400);
  if (Object.keys(data).some((k) => !k || !allowed.split(" ").includes(k)))
    return failure(400);
  const r = await fetch(api + "/organizations/" + session.org + "/" + path, {
    method,
    cache: "no-store",
    redirect: "error",
    signal: AbortSignal.timeout(12000),
    headers: {
      Authorization: "Bearer " + session.token,
      "Content-Type": "application/json",
    },
    body: method === "GET" || !allowed ? undefined : JSON.stringify(data),
  });
  if (!r.ok)
    return failure(
      [400, 401, 403, 404, 409, 422, 429].includes(r.status) ? r.status : 503,
    );
  if (action === "list") {
    const result = await r.json();
    const rows = result[key].map((item: Record<string, unknown>) => {
      if (
        !isId(item.id) ||
        (item.organization_id !== undefined &&
          item.organization_id !== session.org)
      )
        throw Error();
      const visible = (
        fields +
        " id status score score_category contact_permission eligible cancelled message title is_read summary channel created_at"
      ).split(" ");
      return Object.fromEntries(
        Object.entries(item).filter(
          ([k, v]) =>
            k !== "system_prompt" &&
            visible.includes(k) &&
            ["string", "boolean", "number"].includes(typeof v),
        ),
      );
    });
    const next = result.next_cursor;
    return NextResponse.json(
      {
        rows,
        total: count(result.total ?? rows.length),
        cursor: next ? { id: next.id, created_at: next.created_at } : null,
      },
      { headers },
    );
  }
  if (action === "preview") {
    const result = await r.json();
    return NextResponse.json(
      {
        intent: label(result.intent),
        match: result.match ? label(result.match) : null,
      },
      { headers },
    );
  }
  if (action === "import")
    return NextResponse.json(
      { count: count((await r.json()).count) },
      { headers },
    );
  return NextResponse.json({ ok: true }, { headers });
}
export async function POST(req: NextRequest) {
  const origin = req.headers.get("origin");
  if (
    !origin ||
    !/^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/.test(origin) ||
    new URL(origin).host !== req.headers.get("host")
  )
    return failure(403);
  if (req.headers.get("content-type")?.split(";")[0] !== "application/json")
    return failure(415);
  const length = Number(req.headers.get("content-length"));
  if (!Number.isSafeInteger(length) || length < 1 || length > 250000)
    return failure(413);
  const input = await req.json().catch(() => null);
  const prior = req.cookies?.get(cookie)?.value ?? "";
  for (const [key, value] of sessions)
    if (value.expires <= Date.now()) sessions.delete(key);
  const current = sessions.get(prior);
  if (input?.action !== undefined) {
    if (!current || current.tag !== input.tag || current.origin !== origin)
      return failure(401);
    if (input.action === "logout") {
      sessions.delete(prior);
      const response = NextResponse.json({ ok: true }, { headers });
      response.cookies.set(cookie, "", {
        path: "/api/workspace",
        maxAge: 0,
        httpOnly: true,
        sameSite: "strict",
      });
      return response;
    }
    if (input.action !== "refresh") {
      try {
        return await command(input, current);
      } catch {
        return failure(503);
      }
    }
  } else {
    if (length > 4096) return failure(413);
    if (
      typeof input?.email !== "string" ||
      typeof input?.password !== "string" ||
      !input.email.trim() ||
      !input.password
    )
      return failure(400);
  }
  const options = {
    cache: "no-store",
    redirect: "error",
    signal: AbortSignal.timeout(8000),
  } as const;
  try {
    let session = current;
    if (input.action !== "refresh") {
      const auth = await fetch(api + "/auth/login", {
        ...options,
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          email: input.email.trim(),
          password: input.password,
        }),
      });
      if (!auth.ok)
        return failure(
          auth.status === 429 ? 429 : auth.status >= 500 ? 503 : 401,
        );
      const { user, access_token: token } = await auth.json();
      if (user?.role !== "admin") return failure(403);
      const org = user.organization_id;
      if (
        typeof org !== "string" ||
        !uuid.test(org) ||
        typeof token !== "string" ||
        !token
      )
        return failure(502);
      session = {
        org,
        token,
        name: label(user.name),
        origin,
        tag: crypto.randomUUID(),
        expires: Date.now() + 900000,
      };
    }
    if (!session) return failure(401);
    const { org, token } = session;
    const [staff, data] = await Promise.all(
      ["ai-employees", "execution-analytics"].map(async (path) => {
        const response = await fetch(
          api + "/organizations/" + org + "/" + path,
          {
            ...options,
            headers: { Authorization: "Bearer " + token },
          },
        );
        if (!response.ok) {
          if (response.status === 401 || response.status === 403) {
            throw new Error("authorization");
          }
          throw Error();
        }
        return response.json();
      }),
    );
    if (
      data.organization_id !== org ||
      !Array.isArray(staff.employees) ||
      !Array.isArray(data.employee_statistics)
    )
      return failure(502);
    const stats = new Map<string, number>();
    for (const entry of data.employee_statistics)
      stats.set(entry.employee_id, count(entry.total_executions));
    const people = staff.employees.map((p: Record<string, string>) => {
      if (
        p.organization_id !== org ||
        typeof p.id !== "string" ||
        !uuid.test(p.id)
      )
        throw Error();
      return {
        name: label(p.name),
        role: label(p.role),
        language: label(p.language),
        status: label(p.status),
        tasks: stats.get(p.id) ?? 0,
      };
    });
    const s = data.summary;
    const response = NextResponse.json(
      {
        name: session.name,
        tag: session.tag,
        expires: session.expires,
        people,
        totals: {
          completed: count(s.completed),
          running: count(s.running),
          pending: count(s.pending),
          failed: count(s.failed),
          total: count(s.total_executions),
        },
      },
      { headers },
    );
    if (input.action !== "refresh") {
      if (sessions.size >= 256) return failure(429);
      sessions.delete(prior);
      const key = crypto.randomUUID();
      sessions.set(key, session);
      setTimeout(() => sessions.delete(key), 900000).unref();
      response.cookies.set(cookie, key, {
        httpOnly: true,
        sameSite: "strict",
        secure: origin.startsWith("https:"),
        path: "/api/workspace",
        maxAge: 900,
      });
    }
    return response;
  } catch (error) {
    if (error instanceof Error && error.message === "authorization") {
      sessions.delete(prior);
      return failure(401);
    }
    return failure(503);
  }
}

export async function GET() {
  try {
    const r = await fetch(api + "/test", {
      cache: "no-store",
      redirect: "error",
      signal: AbortSignal.timeout(2500),
    });
    if (r.ok && (await r.json()).message === "MADHU API connection successful")
      return NextResponse.json({ ok: true }, { headers });
  } catch {
    /* Local API may be stopped. */
  }
  return failure(503);
}
