const paths = {
  overview: "M3 4h7v7H3z M14 4h7v7h-7z M3 15h7v6H3z M14 15h7v6h-7z",
  people:
    "M16 21v-2a5 5 0 0 0-5-5H8a5 5 0 0 0-5 5v2 M13.5 7.5a4 4 0 1 1-8 0 4 4 0 1 1 8 0 M17 4q6 4 0 7 M18 15q4 1 3.5 6",
  chart: "M4 20V11m5 9V4m6 16V9m5 11V6",
  pulse: "M2 12h5l3-9 4 18 3-9h5",
  check: "M21 12a9 9 0 1 1-6-8 M8 11l4 4 9-10",
  clock: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0 M12 7v5l3 2",
  right: "M5 12h14m-6-6 6 6-6 6",
  next: "M9 6l6 6-6 6",
  calendar:
    "M5 5h14q2 0 2 2v12q0 2-2 2H5q-2 0-2-2V7q0-2 2-2 M7 3v4m10-4v4M3 10h18",
  wave: "M3 10v4m4-8v12m5-15v18m5-15v12m4-8v4",
  search: "M17 10.5a6.5 6.5 0 1 1-13 0 6.5 6.5 0 1 1 13 0 M16 16l5 5",
  menu: "M3 6h18M3 12h18M3 18h18",
  close: "M6 6l12 12M6 18 18 6",
  login: "M14 4h5q2 0 2 2v12q0 2-2 2h-5M3 12h12m-5-5 5 5-5 5",
  stack: "M2 7l10-5 10 5-10 5z M2 12l10 5 10-5M2 17l10 5 10-5",
  lock: "M6 10h12v11H6z M8 10V7a4 4 0 0 1 8 0v3 M12 15v2",
  refresh: "M20 5v6h-6m6-1a8 8 0 1 0-1 7",
  down: "M6 9l6 6 6-6",
  info: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0 M12 11v5m0-9v.2",
  target:
    "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0 M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0",
};
export type Glyph = keyof typeof paths;
export function Icon({ name, size = 19 }: { name: Glyph; size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden
    >
      <path d={paths[name]} />
    </svg>
  );
}

export function Waves() {
  return (
    <svg
      viewBox="0 0 800 240"
      preserveAspectRatio="none"
      className="waves"
      aria-hidden
    >
      <defs>
        <linearGradient id="ribbon">
          <stop stopColor="#9f8ff9" stopOpacity="0" />
          <stop offset=".34" stopColor="#9374f2" />
          <stop offset=".66" stopColor="#5730da" />
          <stop offset="1" stopColor="#5b96ed" />
        </linearGradient>
        <linearGradient id="silk">
          <stop stopColor="#bbb0ff" stopOpacity="0" />
          <stop offset=".45" stopColor="#a989ff" />
          <stop offset=".74" stopColor="#fcfaff" />
          <stop offset="1" stopColor="#9de2ff" />
        </linearGradient>
      </defs>
      {Array.from({ length: 88 }, (_, i) => (
        <path
          key={i}
          d={`M0 ${152 + i} C215 ${314 - i},250 ${-29 + i * 1.7},406 ${112 + i * 0.94} S650 ${285 - i * 3.75},820 ${28 + i * 0.92}`}
          fill="none"
          stroke="url(#ribbon)"
          strokeWidth="1.35"
          opacity=".71"
        />
      ))}
      {Array.from({ length: 52 }, (_, i) => (
        <path
          key={i}
          d={`M10 ${98 + i * 1.6} C280 ${80 + i * 5},382 ${280 - i * 5},540 ${106 + i * 1.1} S691 ${-19 + i * 4},820 ${150 - i * 0.8}`}
          fill="none"
          stroke="url(#silk)"
          strokeWidth="1.1"
          opacity=".78"
        />
      ))}
      {[
        [423, 56, 7],
        [663, 45, 11],
        [562, 192, 6],
        [276, 140, 5],
        [742, 174, 8],
      ].map(([x, y, r]) => (
        <path
          key={x}
          transform={`translate(${x} ${y}) scale(${r / 8})`}
          d="M0-10Q1-1 9 0Q1 1 0 10Q-1 1-9 0Q-1-1 0-10"
          fill="white"
        />
      ))}
    </svg>
  );
}

export function Portrait({ index }: { index: number }) {
  const i = index % 4,
    woman = i % 2 === 0,
    skin = ["#cd885e", "#ae6242", "#e8a074", "#c78350"][i];
  return (
    <svg className="portrait" viewBox="0 0 60 60" aria-hidden>
      <rect
        width="60"
        height="60"
        fill={["#fbd6bc", "#c6dfef", "#d7cbfa", "#bce6e0"][i]}
      />
      {woman && (
        <path
          d="M10 51Q7 44 11 29Q10 6 30 6Q50 5 49 30L53 53Z"
          fill="#2d202b"
        />
      )}
      <path
        d="M6 64Q7 45 30 44Q53 45 54 64"
        fill={["#793bc4", "#335185", "#d34d79", "#12665d"][i]}
      />
      <path d="M24 37V46Q30 54 36 46V37" fill={skin} />
      <path
        d="M16 23Q13 9 30 9Q47 9 44 24L43 33Q38 45 30 44Q22 44 17 33Z"
        fill={skin}
      />
      <path
        d={
          woman
            ? "M14 28Q10 3 30 7Q50 4 46 30Q33 23 31 15Q28 22 14 28"
            : "M16 28Q7 14 16 12Q19 2 36 8Q52 9 44 28L40 18Q32 24 20 19Z"
        }
        fill="#2d202b"
      />
      <g fill="#2d202b">
        <circle cx="24" cy="28" r="1.45" />
        <circle cx="36" cy="28" r="1.45" />
      </g>
      <path
        d="M26 35Q30 39 34 35"
        fill="none"
        stroke="#6a2821"
        strokeLinecap="round"
        strokeWidth="1.6"
      />
      {woman && (
        <g fill="#ffd373">
          <circle cx="15" cy="34" r="2" />
          <circle cx="45" cy="34" r="2" />
        </g>
      )}
      {i === 3 && (
        <path
          d="M16 28Q18 51 30 46Q44 47 44 28Q37 38 30 39Q23 39 16 28"
          fill="#342228"
        />
      )}
    </svg>
  );
}
