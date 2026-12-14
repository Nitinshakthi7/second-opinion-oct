import React, {useMemo} from 'react';
import {AbsoluteFill, Series, useCurrentFrame, interpolate, Easing} from 'remotion';
import OCT from './oct.js';

// Same tokens as the landing page. Every text is 40 px or larger.
const C = {bg: '#050B16', navy: '#0B2545', navy2: '#13315C', text: '#F7FAFC', muted: '#B8C4D2', accent: '#7FD1D8', amber: '#F2A541'};
const SANS = '"Segoe UI Variable Display","Segoe UI",system-ui,Arial,sans-serif';
const MONO = 'Consolas,"Cascadia Mono",monospace';
const DUR = [150, 180, 270, 300, 240, 240, 180, 240, 240, 210, 150, 180];
export const TOTAL = DUR.reduce((a, b) => a + b, 0); // 2580 frames = 86 s at 30 fps
const NAMES = ['COLD OPEN', 'TITLE', 'PROBLEM', 'INTO THE EYE', 'INPUT', 'RETRIEVE', 'PREDICT', 'ABSTAIN', 'ONE BACKBONE', 'TRIAGE', 'RESULTS', 'TAKEAWAY'];

const K = {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'};
const prog = (f, a, b) => interpolate(f, [a, b], [0, 1], {...K, easing: Easing.out(Easing.cubic)});
const lin = (f, a, b, x, y) => interpolate(f, [a, b], [x, y], K);

// Park-Miller grids: made up, not scans.
const grid = (seed) => {
  let s = seed;
  const rand = () => (s = (s * 16807) % 2147483647) / 2147483647;
  const out = [];
  for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
    const v = Math.min(1, Math.max(0, 0.35 + 0.4 * Math.sin(y / 4) + (rand() - 0.5) * 0.3));
    out.push([x, y, Math.round(v * 255)]);
  }
  return out;
};
const Grid = ({seed, size}) => {
  const cells = useMemo(() => grid(seed), [seed]);
  return (
    <svg width={size} height={size} viewBox="0 0 28 28" shapeRendering="crispEdges" style={{display: 'block'}}>
      {cells.map(([x, y, g]) => <rect key={x + ',' + y} x={x} y={y} width="1" height="1" fill={`rgb(${g},${g},${g})`} />)}
    </svg>
  );
};

const T = ({size = 48, color = C.text, weight = 400, mono, style, children}) => (
  <div style={{fontSize: size, color, fontWeight: weight, fontFamily: mono ? MONO : SANS, lineHeight: 1.2, ...style}}>{children}</div>
);
const Col = ({style, children}) => (
  <div style={{position: 'absolute', inset: 0, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: 32, textAlign: 'center', ...style}}>{children}</div>
);

const Chrome = () => {
  const f = useCurrentFrame();
  let i = 0, acc = 0;
  while (i < 11 && f >= acc + DUR[i]) { acc += DUR[i]; i++; }
  return (
    <AbsoluteFill style={{background: C.bg, backgroundImage: `linear-gradient(${C.navy} 1px,transparent 1px),linear-gradient(90deg,${C.navy} 1px,transparent 1px)`, backgroundSize: '80px 80px'}}>
      <div style={{position: 'absolute', left: 60, top: 40, fontFamily: SANS, fontWeight: 700, fontSize: 40, color: C.text, letterSpacing: 2}}>SECOND OPINION</div>
      <div style={{position: 'absolute', left: 480, top: 40, fontFamily: MONO, fontSize: 40, color: C.muted}}>{String(i + 1).padStart(2, '0')} / {NAMES[i]}</div>
      <div style={{position: 'absolute', right: 60, top: 32, fontFamily: MONO, fontSize: 40, color: C.bg, background: C.amber, padding: '4px 16px', borderRadius: 8}}>ILLUSTRATION · NOT A MODEL OUTPUT</div>
      <div style={{position: 'absolute', left: 60, bottom: 24, fontFamily: SANS, fontSize: 40, color: C.text}}>Research and teaching prototype. Not a diagnostic tool.</div>
    </AbsoluteFill>
  );
};
// the credit sits above the disclaimer so both fit at 40 px
const Credit = () => <div style={{position: 'absolute', left: 60, bottom: 74, fontFamily: SANS, fontSize: 40, color: C.muted}}>OCTMNIST · Yang et al. · CC BY 4.0</div>;

const Stage = ({children}) => <div style={{position: 'absolute', left: 0, right: 0, top: 120, height: 820}}>{children}</div>;

const S1 = () => {
  const f = useCurrentFrame();
  const g = prog(f, 0, 40);
  const n = Math.floor(lin(f, 40, 115, 0, 30));
  return (
    <Col>
      <div style={{width: 260 * g, height: 260 * g, borderRadius: '50%', background: `radial-gradient(${C.accent}, ${C.bg} 70%)`}} />
      <T size={96} weight={600}>{'When should a model hold back?'.slice(0, n)}</T>
    </Col>
  );
};

const S2 = () => {
  const f = useCurrentFrame();
  const letters = 'SECOND OPINION'.split('');
  return (
    <Col>
      <div style={{fontFamily: SANS, fontWeight: 700, fontSize: 200, letterSpacing: -8, color: C.text, whiteSpace: 'pre'}}>
        {letters.map((ch, i) => {
          const p = prog(f, i * 3, i * 3 + 24);
          return <span key={i} style={{display: 'inline-block', opacity: p, transform: `translateY(${(1 - p) * 90}px)`}}>{ch}</span>;
        })}
      </div>
      <T size={48} color={C.muted} style={{maxWidth: 1500, opacity: prog(f, 70, 100)}}>Retinal OCT image classification with case-based explanation and selective abstention.</T>
    </Col>
  );
};

const S3 = () => {
  const f = useCurrentFrame();
  const i = Math.min(2, Math.floor(f / 90));
  const cards = [['ALWAYS ANSWERS.', 'Softmax must pick a class for any input, even a blank square.'], ['HEAT MAPS OFTEN WRONG.', 'Saliency maps often fail localisation checks.'], ['EVERY CASE EQUALLY URGENT.', 'First-in, first-out (FIFO) queues ignore urgency.']];
  return (
    <Col>
      <div style={{background: C.amber, borderRadius: 8, padding: '80px 100px', width: 1600, display: 'flex', flexDirection: 'column', gap: 36}}>
        <T size={110} weight={800} color={C.navy}>{cards[i][0]}</T>
        <T size={52} color={C.navy}>{cards[i][1]}</T>
      </div>
    </Col>
  );
};

const Fibres = () => {
  const lines = useMemo(() => Array.from({length: 90}, (_, k) => {
    const a = (k / 90) * Math.PI * 2;
    return [Math.cos(a) * 70, Math.sin(a) * 70, Math.cos(a) * 150, Math.sin(a) * 150];
  }), []);
  return <>{lines.map((l, k) => <line key={k} x1={l[0]} y1={l[1]} x2={l[2]} y2={l[3]} stroke={C.accent} strokeOpacity="0.4" strokeWidth="2" />)}</>;
};
const Vessels = () => {
  const paths = useMemo(() => {
    let s = 7;
    const rand = () => (s = (s * 16807) % 2147483647) / 2147483647;
    return [-2.5, -1.2, 0.9, 2.3, 3.1].map((a0) => {
      let x = 190, y = -40, a = a0, d = `M${x} ${y}`;
      for (let i = 0; i < 12; i++) { a += (rand() - 0.5) * 0.4; x += Math.cos(a) * 45; y += Math.sin(a) * 45; d += ` L${x} ${y}`; }
      return d;
    });
  }, []);
  return <>{paths.map((d, k) => <path key={k} d={d} fill="none" stroke={C.bg} strokeOpacity="0.6" strokeWidth="8" strokeLinecap="round" />)}</>;
};
const Slice = () => {
  const bands = [[0, 0.07, 170], [0.07, 0.12, 90], [0.12, 0.17, 140], [0.17, 0.21, 70], [0.21, 0.31, 110], [0.31, 0.34, 190], [0.34, 0.37, 235], [0.37, 0.5, 80]];
  const xs = Array.from({length: 81}, (_, k) => -400 + k * 10);
  const dip = (x) => Math.exp(-Math.pow(x / 90, 2));
  const H = 520, top = -260;
  const edge = (frac, x) => {
    const inner = Math.min(frac, 0.21), thin = 1 - 0.95 * dip(x);
    return top + H * (0.2 + 0.21 - 0.21 * thin + inner * thin + Math.max(0, frac - 0.21));
  };
  return (
    <>
      <rect x="-400" y={top} width="800" height={H + 40} fill="rgb(0,0,0)" />
      {bands.map(([a, b, g], k) => {
        const up = xs.map((x) => `${x},${edge(a, x)}`);
        const dn = xs.slice().reverse().map((x) => `${x},${edge(b, x)}`);
        return <polygon key={k} points={[...up, ...dn].join(' ')} fill={`rgb(${g},${g},${g})`} />;
      })}
    </>
  );
};
const S4 = () => {
  const f = useCurrentFrame();
  const zoom = Math.pow(2.4, f / 100);
  const cap = f < 100 ? 'Light enters through the pupil.' : 'OCT images the retina in cross-section.';
  return (
    <>
      <svg width="1920" height="820" viewBox="-960 -410 1920 820" style={{position: 'absolute', left: 0, top: 0}}>
        {f < 100 && (
          <g transform={`translate(0 -40) scale(${zoom})`}>
            <path d="M-420 0 Q0 -260 420 0 Q0 260 -420 0Z" fill={C.navy} stroke={C.text} strokeWidth={4 / zoom} />
            <circle r="150" fill={C.navy2} stroke={C.text} strokeOpacity="0.5" strokeWidth={3 / zoom} />
            <Fibres />
            <circle r={70 + prog(f, 60, 100) * 30} fill={C.bg} />
          </g>
        )}
        {f >= 100 && f < 200 && (
          <g transform="translate(0 -80) scale(0.83)">
            <circle r="360" fill={C.amber} fillOpacity="0.45" stroke={C.muted} strokeWidth="3" />
            <circle cx="-110" cy="20" r="40" fill={C.bg} fillOpacity="0.35" />
            <circle cx="190" cy="-40" r="52" fill={C.text} fillOpacity="0.8" />
            <Vessels />
            <line x1="-360" x2="360" y1={lin(f, 120, 170, -360, 20)} y2={lin(f, 120, 170, -360, 20)} stroke={C.accent} strokeWidth="5" opacity={prog(f, 115, 125)} />
          </g>
        )}
        {f >= 200 && (
          <g transform={`translate(0 ${-40 + (1 - prog(f, 200, 225)) * 20})`} opacity={prog(f, 200, 220)}>
            <Slice />
          </g>
        )}
      </svg>
      <T size={56} weight={600} style={{position: 'absolute', left: 0, right: 0, bottom: 70, textAlign: 'center'}}>{cap}</T>
      <T size={40} mono color={C.accent} style={{position: 'absolute', left: 0, right: 0, bottom: 10, textAlign: 'center'}}>Diagram, not a scan.</T>
    </>
  );
};

const S5 = () => {
  const f = useCurrentFrame();
  const rows = Math.floor(prog(f, 0, 150) * 28);
  return (
    <>
      <div style={{position: 'absolute', left: 120, top: 20, width: 620}}>
        <img src={OCT} width="560" height="560" style={{imageRendering: 'pixelated', display: 'block', clipPath: `inset(0 0 ${(1 - rows / 28) * 100}% 0)`, border: `2px solid ${C.accent}`}} />
        <T size={40} color={C.muted} style={{marginTop: 20}}>OCTMNIST test image, 28×28 greyscale, enlarged for display</T>
      </div>
      <div style={{position: 'absolute', left: 840, top: 40, width: 1000, display: 'flex', flexDirection: 'column', gap: 36}}>
        <T size={96} weight={700}>One scan. Four classes.</T>
        <T size={52} color={C.muted}>Each OCT image becomes a grid of 28 × 28 greyscale pixels.</T>
        <div style={{display: 'flex', gap: 24, flexWrap: 'wrap'}}>
          {['CNV', 'DME', 'DRUSEN', 'NORMAL'].map((c, i) => (
            <T key={c} size={52} mono style={{border: `3px solid ${C.accent}`, borderRadius: 8, padding: '8px 24px', opacity: prog(f, 150 + i * 12, 170 + i * 12)}}>{c}</T>
          ))}
        </div>
      </div>
    </>
  );
};

const S6 = () => {
  const f = useCurrentFrame();
  const tiles = [[11, 'CNV', 'matches', 0], [13, 'CNV', 'matches', 0], [17, 'NORMAL', 'differs from prediction', 1], [19, 'NORMAL', 'differs from prediction', 1], [23, 'NORMAL', 'differs from prediction', 1]];
  return (
    <>
      <T size={64} weight={700} style={{position: 'absolute', left: 60, top: 10}}><span style={{color: C.accent, fontFamily: MONO}}>01</span> Retrieve · Do the neighbours agree?</T>
      <div style={{position: 'absolute', left: 60, right: 60, top: 130, display: 'flex', gap: 30}}>
        {tiles.map(([seed, a, b, d], i) => {
          const p = prog(f, 20 + i * 14, 40 + i * 14);
          return (
            <div key={seed} style={{flex: 1, opacity: p, transform: `translateY(${(1 - p) * 30}px)`, border: `4px ${d ? 'dashed' : 'solid'} ${C.muted}`, borderRadius: 8, padding: 10}}>
              <Grid seed={seed} size={300} />
              <T size={40} mono style={{marginTop: 10}}>{a} · {b}</T>
            </div>
          );
        })}
      </div>
      <T size={44} color={C.muted} style={{position: 'absolute', left: 60, top: 700}}>Made-up grids. Not retinal scans.</T>
      <T size={44} color={C.text} style={{position: 'absolute', left: 60, top: 755}}>Similarity, not proof of the model's reasoning.</T>
    </>
  );
};

const S7 = () => {
  const f = useCurrentFrame();
  const bars = [['CNV', 0.62], ['DME', 0.1], ['DRUSEN', 0.06], ['NORMAL', 0.22]];
  return (
    <>
      <T size={80} weight={700} style={{position: 'absolute', left: 120, top: 20}}><span style={{color: C.accent, fontFamily: MONO}}>02</span> Predict</T>
      <div style={{position: 'absolute', left: 120, top: 190, display: 'flex', flexDirection: 'column', gap: 40}}>
        {bars.map(([n, w], i) => (
          <div key={n} style={{display: 'flex', alignItems: 'center', gap: 40}}>
            <T size={52} mono style={{width: 320}}>{n}</T>
            <div style={{width: 1300, height: 64, border: `3px solid ${C.muted}`, borderRadius: 8, overflow: 'hidden'}}>
              <div style={{width: '100%', height: '100%', background: C.accent, transformOrigin: 'left', transform: `scaleX(${w * prog(f, 20 + i * 15, 70 + i * 15)})`}} />
            </div>
          </div>
        ))}
      </div>
      <T size={44} color={C.muted} style={{position: 'absolute', left: 120, top: 700}}>model confidence (not calibrated)</T>
    </>
  );
};

const S8 = () => {
  const f = useCurrentFrame();
  const p = prog(f, 0, 25);
  const second = f >= 150;
  return (
    <>
      {!second && (
        <div style={{position: 'absolute', inset: 0, background: C.amber, clipPath: `inset(${(1 - p) * 100}% 0 0 0)`, display: 'flex', flexDirection: 'column', justifyContent: 'center', padding: '0 100px', gap: 36}}>
          <T size={190} weight={800} color={C.navy} style={{lineHeight: 1}}>DEFER TO CLINICIAN</T>
          <T size={56} color={C.navy} style={{maxWidth: 1500}}>Only 2 of 5 similar training cases are also CNV; at least 3 are needed.</T>
        </div>
      )}
      {second && (
        <div style={{position: 'absolute', inset: 0, display: 'flex', gap: 40, padding: '60px 60px', alignItems: 'stretch'}}>
          <div style={{flex: 1, background: C.amber, borderRadius: 8, padding: 50, display: 'flex', flexDirection: 'column', gap: 24}}>
            <T size={80} weight={800} color={C.navy}>DEFER TO CLINICIAN</T>
            <T size={44} color={C.navy}>Only 2 of 5 similar training cases are also CNV; at least 3 are needed.</T>
          </div>
          <div style={{flex: 1, border: `4px solid ${C.accent}`, borderRadius: 8, padding: 50, opacity: prog(f, 150, 175)}}>
            <T size={52}><span style={{color: C.accent, fontWeight: 700}}>AUTO-REPORT</span> only when the top class leads clearly and at least 3 of 5 neighbours agree.</T>
          </div>
        </div>
      )}
    </>
  );
};

const Box = ({w = 420, children, style}) => (
  <T size={48} style={{width: w, padding: '24px 20px', border: `4px solid ${C.accent}`, borderRadius: 8, textAlign: 'center', background: C.navy, ...style}}>{children}</T>
);
const S9 = () => {
  const f = useCurrentFrame();
  const a = (s) => ({opacity: prog(f, s, s + 20)});
  return (
    <>
      <T size={88} weight={700} style={{position: 'absolute', left: 0, right: 0, top: 20, textAlign: 'center'}}>Two outputs. One backbone.</T>
      <div style={{position: 'absolute', left: 60, right: 60, top: 230, display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 40}}>
        <Box w={340} style={a(20)}>OCT scan</Box>
        <T size={80} color={C.accent} style={a(40)}>→</T>
        <Box w={440} style={a(50)}>image features</Box>
        <T size={80} color={C.accent} style={a(70)}>→</T>
        <div style={{display: 'flex', flexDirection: 'column', gap: 30}}>
          <Box w={460} style={a(80)}>class scores</Box>
          <Box w={460} style={a(95)}>similar cases</Box>
        </div>
      </div>
      <T size={48} color={C.muted} style={{position: 'absolute', left: 160, right: 160, top: 600, textAlign: 'center', opacity: prog(f, 130, 160)}}>Both use the same features, so agreement is not independent confirmation.</T>
    </>
  );
};

const S10 = () => {
  const f = useCurrentFrame();
  const ids = [12, 5, 17, 9, 3];
  const p = prog(f, 70, 130);
  const pos = (id) => {
    const i = ids.indexOf(id);
    const to = id === 17 ? 0 : i < 2 ? i + 1 : i;
    return 360 + (i + (to - i) * p) * 220;
  };
  const row = (label, top, moving) => (
    <>
      <T size={52} mono style={{position: 'absolute', left: 60, top: top + 20}}>{label}</T>
      {ids.map((id, i) => (
        <T key={id} size={52} mono weight={700} style={{position: 'absolute', top, left: moving ? pos(id) : 360 + i * 220, width: 190, textAlign: 'center', padding: '16px 0', borderRadius: 8, border: `4px solid ${id === 17 && moving && p > 0.5 ? C.amber : C.muted}`, background: id === 17 && moving && p > 0.5 ? C.amber : C.navy, color: id === 17 && moving && p > 0.5 ? C.navy : C.text}}>
          #{id}
        </T>
      ))}
    </>
  );
  return (
    <>
      <T size={88} weight={700} style={{position: 'absolute', left: 60, top: 0}}>Who gets read first?</T>
      {row('FIFO', 190, false)}
      {row('PRIORITY', 360, true)}
      <T size={40} mono color={C.amber} style={{position: 'absolute', left: 360, top: 300, opacity: prog(f, 125, 140)}}>PROMOTED</T>
      <T size={52} style={{position: 'absolute', left: 60, top: 570}}>Ageing rule: case 17 promoted after 40 steps.</T>
      <T size={44} color={C.muted} style={{position: 'absolute', left: 60, top: 640}}>Synthetic triage simulation.</T>
    </>
  );
};

const S11 = () => {
  const f = useCurrentFrame();
  return (
    <Col>
      <T size={120} weight={800} style={{opacity: prog(f, 0, 20)}}>No results yet</T>
      <T size={56} color={C.muted} style={{opacity: prog(f, 30, 55)}}>Official split → three seeds → mean score per model</T>
      <T size={96} mono color={C.accent} style={{opacity: prog(f, 70, 95)}}>Macro F1 X.XX ± X.XX</T>
    </Col>
  );
};

const S12 = () => {
  const f = useCurrentFrame();
  const lines = ['See the scan.', 'Check the evidence.', 'Know when to defer.'];
  return (
    <Col>
      {lines.map((l, i) => (
        <T key={l} size={130} weight={800} color={i === 2 ? C.amber : C.text} style={{opacity: prog(f, i * 35, i * 35 + 25), transform: `translateY(${(1 - prog(f, i * 35, i * 35 + 25)) * 40}px)`}}>{l}</T>
      ))}
    </Col>
  );
};

const SCENES = [S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, S12];

export const Explainer = () => (
  <AbsoluteFill>
    <Chrome />
    <Credit />
    <Stage>
      <Series>
        {SCENES.map((S, i) => (
          <Series.Sequence key={i} durationInFrames={DUR[i]}>
            <S />
          </Series.Sequence>
        ))}
      </Series>
    </Stage>
  </AbsoluteFill>
);
