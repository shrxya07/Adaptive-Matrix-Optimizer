import { useEffect, useMemo, useState } from 'react'
import { BarChart, Bar, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts'

const SIZES = [128, 256, 512, 1024, 2048], TILES = [16, 32, 64, 128]
const COLORS = ['#38bdf8', '#34d399', '#fbbf24', '#f472b6', '#a78bfa']
const f = (x, d = 2) => (x == null || isNaN(x) ? '-' : Number(x).toFixed(d))
const api = async (url, body) => {
  const r = await fetch(url, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : undefined)
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText)
  return r.json()
}
const Card = ({ title, children, className = '' }) => (
  <section className={`rounded-xl border border-slate-800 bg-slate-900 p-4 ${className}`}>
    <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-sky-400">{title}</h2>{children}
  </section>
)
const Stat = ({ label, value, unit }) => (
  <div className="rounded-lg bg-slate-800 p-3"><div className="text-xs text-slate-400">{label}</div>
    <div className="text-2xl font-bold text-slate-100">{value}<span className="ml-1 text-sm font-normal text-slate-400">{unit}</span></div></div>
)
const Sel = ({ label, value, onChange, opts }) => (
  <label className="block text-xs text-slate-400">{label}
    <select value={value} onChange={e => onChange(e.target.value)} className="mt-1 w-full rounded bg-slate-800 p-2 text-sm text-slate-100">
      {opts.map(o => <option key={o} value={o}>{o}</option>)}</select></label>
)
const ChartBox = ({ children }) => <div className="h-64"><ResponsiveContainer>{children}</ResponsiveContainer></div>
const tip = { contentStyle: { background: '#0f172a', border: '1px solid #334155' } }

export default function App() {
  const [hw, setHw] = useState(null), [data, setData] = useState({ sweep: [], live: [] })
  const [n, setN] = useState(512), [sched, setSched] = useState('dynamic'), [blocked, setBlocked] = useState(true)
  const [threads, setThreads] = useState(4), [tile, setTile] = useState(64), [reps, setReps] = useState(3)
  const [res, setRes] = useState(null), [ada, setAda] = useState(null), [busy, setBusy] = useState(''), [err, setErr] = useState('')

  const loadResults = () => api('/api/results').then(setData).catch(e => setErr(e.message))
  useEffect(() => { api('/api/hardware').then(h => { setHw(h); setThreads(h.logical_processors) }).catch(e => setErr('Backend/engine unavailable: ' + e.message)); loadResults() }, [])

  const algo = sched === 'sequential' ? (blocked ? 'blocked_seq' : 'seq') : (blocked ? 'blocked_omp' : 'omp')
  const run = async (kind) => {
    setErr(''); setBusy(kind)
    try {
      if (kind === 'bench') setRes((await api('/api/benchmark', { n, algo, sched: sched === 'sequential' ? 'static' : sched, threads: +threads, tile: +tile, reps: +reps })).result)
      else setAda(await api('/api/adaptive', { n, threads: +threads, reps: +reps }))
      loadResults()
    } catch (e) { setErr(e.message) } finally { setBusy('') }
  }

  const tcounts = hw ? [...new Set([1, 2, 4, 8, 16, 32, hw.logical_processors])].filter(t => t <= Math.max(32, hw.logical_processors)).sort((a, b) => a - b) : [1, 2, 4]
  const all = [...data.sweep, ...data.live]
  const sweepN = data.sweep.filter(r => r.n === n)
  const sizesInData = [...new Set(data.sweep.map(r => r.n))]
  const bars = useMemo(() => {   // best (fastest) measured median per implementation at chosen n
    const m = {}; all.filter(r => r.n === n && r.correct).forEach(r => { if (!m[r.label] || r.median_ms < m[r.label].median_ms) m[r.label] = r })
    return Object.values(m).map(r => ({ name: r.label, ms: +f(r.median_ms, 3), speedup: +f(r.speedup, 2) }))
  }, [data, n])
  const scaling = useMemo(() => {
    const ts = [...new Set(sweepN.filter(r => r.algo === 'omp').map(r => r.threads))].sort((a, b) => a - b)
    return ts.map(t => { const o = { threads: t }; ['static', 'dynamic', 'guided'].forEach(s => { const r = sweepN.find(r => r.algo === 'omp' && r.sched === s && r.threads === t); if (r) o[s] = +f(r.speedup, 3) }); return o })
  }, [data, n])
  const tilePerf = useMemo(() => TILES.filter(t => t <= n).map(t => {
    const o = { tile: t }; const s = sweepN.find(r => r.algo === 'blocked_seq' && r.tile === t); if (s) o.blocked_seq = +f(s.gflops, 3)
    const maxT = Math.max(0, ...sweepN.filter(r => r.algo === 'blocked_omp').map(r => r.threads))
    const p = sweepN.find(r => r.algo === 'blocked_omp' && r.tile === t && r.threads === maxT); if (p) o[`blocked_omp (T=${maxT})`] = +f(p.gflops, 3); return o
  }), [data, n])
  const tileKeys = Object.keys(tilePerf[0] || {}).filter(k => k !== 'tile')
  const dist = res ? res.thread_rows.map((v, i) => ({ thread: 'T' + i, items: v })) : []
  const g = Math.min(n / tile, 16)

  return (
    <div className="min-h-screen bg-slate-950 p-6 text-slate-200">
      <header className="mb-6 flex flex-wrap items-end justify-between gap-2">
        <div><h1 className="text-3xl font-bold text-white">Matrix Optimization Studio</h1>
          <p className="text-sm text-slate-400">Adaptive multicore matrix multiplication · OpenMP scheduling + cache blocking</p></div>
        <a href="/api/results/csv" className="rounded bg-sky-600 px-4 py-2 text-sm font-semibold text-white hover:bg-sky-500">Export CSV</a>
      </header>
      {err && <div className="mb-4 rounded border border-red-700 bg-red-950 p-3 text-sm text-red-300">{err}</div>}
      <div className="grid gap-4 lg:grid-cols-3">
        <Card title="System information">
          {hw ? <dl className="space-y-1 text-sm">{[['CPU', hw.cpu], ['Logical processors', hw.logical_processors], ['OpenMP max threads', hw.omp_max_threads], ['OpenMP version', hw.openmp_version], ['Compiler', hw.compiler], ['OS', hw.os]].map(([k, v]) =>
            <div key={k} className="flex justify-between gap-2"><dt className="text-slate-400">{k}</dt><dd className="text-right">{v}</dd></div>)}</dl> : <p className="text-sm text-slate-500">Loading…</p>}
        </Card>
        <Card title="Configuration" className="lg:col-span-2">
          <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
            <Sel label="Matrix size N" value={n} onChange={v => setN(+v)} opts={SIZES} />
            <Sel label="Scheduling" value={sched} onChange={setSched} opts={['sequential', 'static', 'dynamic', 'guided']} />
            <Sel label="Threads" value={threads} onChange={setThreads} opts={tcounts} />
            <Sel label="Tile size" value={tile} onChange={v => setTile(+v)} opts={TILES} />
            <Sel label="Repetitions (median)" value={reps} onChange={setReps} opts={[1, 3, 5, 7]} />
          </div>
          <label className="mt-3 flex items-center gap-2 text-sm"><input type="checkbox" checked={blocked} onChange={e => setBlocked(e.target.checked)} /> Cache blocking (tiled kernel)</label>
          <div className="mt-3 flex flex-wrap gap-3">
            <button disabled={!!busy} onClick={() => run('bench')} className="rounded bg-emerald-600 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-500 disabled:opacity-50">{busy === 'bench' ? 'Running…' : 'Run benchmark'}</button>
            <button disabled={!!busy} onClick={() => run('adapt')} className="rounded bg-violet-600 px-4 py-2 text-sm font-semibold text-white hover:bg-violet-500 disabled:opacity-50">{busy === 'adapt' ? 'Tuning…' : 'Run adaptive optimizer'}</button>
            <span className="self-center text-xs text-slate-500">Engine: {algo} {algo.includes('omp') && `(${sched})`}</span>
          </div>
        </Card>
        <Card title="Results (measured)" className="lg:col-span-3">
          {res ? <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
            <Stat label="Median time" value={f(res.median_ms, 2)} unit="ms" /><Stat label="Speedup vs sequential" value={f(res.speedup, 2)} unit="×" />
            <Stat label="Parallel efficiency" value={f(res.efficiency * 100, 1)} unit="%" /><Stat label="Throughput" value={f(res.gflops, 2)} unit="GFLOP/s" />
            <Stat label="Correctness" value={res.correct ? 'PASS' : 'FAIL'} unit={`err ${res.max_rel_err.toExponential(1)}`} /></div>
            : <p className="text-sm text-slate-500">Run a benchmark to see real measurements.</p>}
        </Card>
        <Card title="Thread distribution (last repetition)">
          {res ? <><ChartBox><BarChart data={dist}><CartesianGrid stroke="#1e293b" /><XAxis dataKey="thread" stroke="#94a3b8" /><YAxis stroke="#94a3b8" /><Tooltip {...tip} /><Bar dataKey="items" fill="#38bdf8" /></BarChart></ChartBox>
            <p className="text-xs text-slate-500">Work items per thread ({res.algo.includes('blocked') ? 'C tiles' : 'matrix rows'}), counted inside the OpenMP loop.</p></> : <p className="text-sm text-slate-500">No run yet.</p>}
        </Card>
        <Card title="Cache blocking layout">
          <div className="grid gap-[2px]" style={{ gridTemplateColumns: `repeat(${g}, 1fr)` }}>
            {Array.from({ length: g * g }, (_, i) => <div key={i} className={`aspect-square rounded-sm ${(Math.floor(i / g) + i % g) % 2 ? 'bg-sky-900' : 'bg-sky-700'} ${i === 0 ? '!bg-amber-400' : ''}`} />)}</div>
          <p className="mt-2 text-xs text-slate-400">{n}×{n} matrix = {(n / tile) ** 2} tiles of {tile}×{tile}{n / tile > 16 && ' (first 16×16 shown)'}. Working set per tile ≈ {f(3 * tile * tile * 8 / 1024, 1)} KiB (A, B, C tiles) — highlighted tile is one OpenMP work item.</p>
        </Card>
        <Card title="Execution time by implementation">
          {bars.length ? <ChartBox><BarChart data={bars}><CartesianGrid stroke="#1e293b" /><XAxis dataKey="name" stroke="#94a3b8" tick={{ fontSize: 9 }} interval={0} angle={-20} height={55} /><YAxis stroke="#94a3b8" /><Tooltip {...tip} /><Bar dataKey="ms" name="best median ms" fill="#34d399" /></BarChart></ChartBox>
            : <p className="text-sm text-slate-500">No measurements for N={n} yet.</p>}
        </Card>
        <Card title={`Thread scalability — speedup (sweep, N=${n})`}>
          {scaling.length ? <ChartBox><LineChart data={scaling}><CartesianGrid stroke="#1e293b" /><XAxis dataKey="threads" stroke="#94a3b8" /><YAxis stroke="#94a3b8" /><Tooltip {...tip} /><Legend />
            {['static', 'dynamic', 'guided'].map((s, i) => <Line key={s} dataKey={s} stroke={COLORS[i]} />)}</LineChart></ChartBox>
            : <p className="text-sm text-slate-500">No sweep data for N={n}. Run <code>engine sweep</code> (sizes in data: {sizesInData.join(', ') || 'none'}).</p>}
        </Card>
        <Card title={`Tile-size performance — GFLOP/s (sweep, N=${n})`}>
          {tileKeys.length ? <ChartBox><BarChart data={tilePerf}><CartesianGrid stroke="#1e293b" /><XAxis dataKey="tile" stroke="#94a3b8" /><YAxis stroke="#94a3b8" /><Tooltip {...tip} /><Legend />
            {tileKeys.map((k, i) => <Bar key={k} dataKey={k} fill={COLORS[i + 1]} />)}</BarChart></ChartBox> : <p className="text-sm text-slate-500">No sweep data for N={n}.</p>}
        </Card>
        <Card title="Adaptive optimizer" className="lg:col-span-3">
          {ada ? <div className="space-y-3 text-sm">
            <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
              <Stat label="Selected configuration" value={ada.final.label} unit={`T=${ada.final.threads}${ada.final.tile ? ' tile=' + ada.final.tile : ''}`} />
              <Stat label="Tuning overhead" value={f(ada.tuning_ms, 1)} unit={`ms · ${ada.candidates_tested} candidates @ N=${ada.probe_n}`} />
              <Stat label="Final multiplication" value={f(ada.final.median_ms, 2)} unit={`ms · ${f(ada.final.gflops, 1)} GFLOP/s`} />
              <Stat label="Tuning + final" value={f(ada.total_adaptive_ms, 1)} unit="ms" /></div>
            <table className="w-full text-left"><thead className="text-xs text-slate-400"><tr><th>Fixed configuration</th><th>Median ms</th><th>Speedup vs seq</th><th>Adaptive final is faster by</th><th>Adaptive incl. tuning is faster by</th></tr></thead>
              <tbody>{ada.fixed.map(x => <tr key={x.result.label + x.result.tile} className="border-t border-slate-800"><td className="py-1">{x.result.label}{x.result.tile ? ` (tile ${x.result.tile})` : ''} T={x.result.threads}</td><td>{f(x.result.median_ms)}</td><td>{f(x.result.speedup)}×</td><td>{f(x.adaptive_final_speedup_over_this)}×</td><td>{f(x.adaptive_total_speedup_over_this)}×</td></tr>)}</tbody></table>
            <p className="text-xs text-slate-500">Values below 1× mean the fixed configuration was faster. Candidates are benchmarked at a probe size ≤512; the winner is then run at N={ada.n}.</p></div>
            : <p className="text-sm text-slate-500">Run the adaptive optimizer to benchmark candidates and compare against fixed configurations.</p>}
        </Card>
      </div>
    </div>
  )
}
