import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import ts from "typescript";

// Load only the local route. Inject a stub transport so no network call is made.
const source = readFileSync(
  new URL("../app/api/workspace/route.ts", import.meta.url),
  "utf8",
);
const { outputText } = ts.transpileModule(source, {
  compilerOptions: {
    module: ts.ModuleKind.CommonJS,
    target: ts.ScriptTarget.ES2022,
  },
});
function handler(transport) {
  const api = {};
  new Function("exports", "require", "fetch", outputText)(
    api,
    createRequire(import.meta.url),
    transport,
  );
  return api.POST;
}
const org = "12345678-0000-4000-b000-000000000001";
const other = "12345678-0000-4000-b000-000000000002";
const origin = "http://127.0.0.1:3106";
function request(
  headers = {},
  body = JSON.stringify({
    email: "admin@example.com",
    password: "fixture",
    organization_id: other,
  }),
) {
  return new Request(origin + "/api/workspace", {
    method: "POST",
    body,
    headers: {
      origin,
      host: "127.0.0.1:3106",
      "content-type": "application/json",
      "content-length": String(Buffer.byteLength(body)),
      ...headers,
    },
  });
}
for (const [name, headers, code] of [
  ["foreign origin", { origin: "https://example.org" }, 403],
  ["mismatched port", { origin: "http://127.0.0.1:3333" }, 403],
  ["oversized body", { "content-length": "4097" }, 413],
  ["form submission", { "content-type": "text/plain" }, 415],
])
  test(name, async () => {
    let calls = 0;
    const response = await handler(() => {
      calls++;
    })(request(headers));
    assert.equal(response.status, code);
    assert.equal(calls, 0);
    assert.match(response.headers.get("cache-control"), /no-store/);
  });
test("bad credentials never disclose backend errors", async () => {
  const response = await handler(() =>
    Response.json({ detail: "private" }, { status: 401 }),
  )(request());
  assert.equal(response.status, 401);
  assert.deepEqual(await response.json(), { ok: false });
});
for (const mode of [
  "valid",
  "wrong organization",
  "wrong employee",
  "member",
  "missing token",
])
  test(mode, async () => {
    const calls = [];
    const route = handler(async (url, options) => {
      calls.push(url);
      assert.equal(options.cache, "no-store");
      assert.equal(options.redirect, "error");
      if (url.endsWith("/login")) {
        assert.deepEqual(JSON.parse(options.body), {
          email: "admin@example.com",
          password: "fixture",
        });
        return Response.json({
          access_token: mode === "missing token" ? null : "fake",
          user: {
            name: "Sample",
            organization_id: org,
            role: mode === "member" ? "member" : "admin",
          },
        });
      }
      assert.ok(url.includes("/organizations/" + org + "/"));
      assert.equal(options.headers.Authorization, "Bearer fake");
      if (url.endsWith("/ai-employees"))
        return Response.json({
          employees: [
            {
              id: other,
              organization_id: mode === "wrong employee" ? other : org,
              system_prompt: "hidden",
              name: "Maya",
              role: "support",
              language: "te",
              status: "active",
            },
          ],
        });
      return Response.json({
        organization_id: mode === "wrong organization" ? other : org,
        employee_statistics: [{ employee_id: other, total_executions: 2 }],
        summary: {
          total_executions: 2,
          completed: 1,
          running: 1,
          failed: 0,
          pending: 0,
        },
      });
    });
    const response = await route(request());
    const body = await response.json();
    assert.match(response.headers.get("cache-control"), /no-store/);
    if (mode === "valid") {
      assert.equal(response.status, 200);
      assert.equal(body.people[0].tasks, 2);
      assert.equal(body.totals.running, 1);
      assert.doesNotMatch(
        JSON.stringify(body),
        /fake|fixture|hidden|prompt|organization_id|access_token/,
      );
    } else {
      assert.ok(response.status >= 400);
      assert.deepEqual(body, { ok: false });
      if (["member", "missing token"].includes(mode))
        assert.equal(calls.length, 1);
    }
  });
for (const scenario of [
  "logout",
  "expiry",
  "invalid tag",
  "wrong organization",
  "invalid route",
  "invalid field",
  "TLS cookie",
]) {
  test("session " + scenario, async (t) => {
    t.mock.timers.enable({ apis: ["Date"], now: 10000 });
    const secure = scenario === "TLS cookie";
    const url = secure ? origin.replace("http:", "https:") : origin;
    let calls = 0;
    const route = handler(async (path, options) => {
      calls++;
      if (path.endsWith("/login"))
        return Response.json({
          user: { name: "Example", organization_id: org, role: "admin" },
          access_token: "private-key",
        });
      assert.ok(path.includes("/organizations/" + org + "/"));
      assert.equal(options.headers.Authorization, "Bearer private-key");
      if (path.endsWith("/execution-analytics"))
        return Response.json({
          organization_id: org,
          employee_statistics: [],
          summary: {
            total_executions: 0,
            completed: 0,
            failed: 0,
            pending: 0,
            running: 0,
          },
        });
      return Response.json({
        employees:
          calls === 2
            ? []
            : [
                {
                  id: other,
                  organization_id:
                    scenario === "wrong organization" ? other : org,
                  name: "Test",
                  system_prompt: "private",
                },
              ],
      });
    });
    const login = await route(request({ origin: url }));
    assert.equal(login.status, 200);
    const cookie = login.headers.get("set-cookie");
    assert.match(cookie, /httponly/i);
    assert.match(cookie, /samesite=strict/i);
    assert.match(cookie, /Max-Age=900/i);
    assert.equal(/; Secure/i.test(cookie), secure);
    const { tag } = await login.json();
    const value = cookie.split(";")[0].split("=")[1];
    const post = (extra = {}) => {
      const req = request(
        { origin: url },
        JSON.stringify({
          tag,
          action: "list",
          resource: "employees",
          ...extra,
        }),
      );
      req.cookies = { get: () => ({ value }) };
      return route(req);
    };
    if (scenario === "expiry") t.mock.timers.tick(900001);
    if (scenario === "logout")
      assert.equal((await post({ action: "logout" })).status, 200);
    const result = await post(
      scenario === "invalid tag"
        ? { tag: other }
        : scenario === "invalid route"
          ? { resource: "../auth" }
          : scenario === "invalid field"
            ? { action: "edit", id: other, data: { organization_id: other } }
            : {},
    );
    assert.equal(
      result.status,
      secure
        ? 200
        : scenario === "wrong organization"
          ? 503
          : ["invalid route", "invalid field"].includes(scenario)
            ? 400
            : 401,
    );
    assert.doesNotMatch(await result.text(), /private|system_prompt/);
    assert.equal(calls, secure || scenario === "wrong organization" ? 4 : 3);
  });
}
