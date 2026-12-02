// Adaptive Multicore Matrix Multiplication Engine (C++17 + OpenMP). C = A*B, row-major, std::vector<double>.
// Commands: info | bench | sweep | adapt | selftest   (options as --key value). Output: JSON on stdout.
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>
using namespace std;
typedef vector<double> V;
typedef map<string, string> Args;

struct Cfg { string algo = "omp", sched = "static"; int threads = 1, tile = 64, chunk = 1; };
struct Res { int n = 0; Cfg c; double med = 0, mn = 0, gflops = 0, speedup = 0, eff = 0, err = 0; int reps = 0; bool ok = false; vector<long> rows; };

static long g_cnt[8 * 1024];  // per-thread work-item counters (padded by 8 to avoid false sharing)
static bool isBlk(const Cfg& c) { return c.algo.rfind("blocked", 0) == 0; }
static string label(const Cfg& c) {
  if (c.algo == "seq") return "sequential";
  if (c.algo == "blocked_seq") return "blocked_seq";
  return string(c.algo == "omp" ? "omp_" : "blocked_omp_") + c.sched;
}

// ---- kernels (i-k-j order: unit-stride access on B and C) ----
static void rowK(const double* A, const double* B, double* C, int n, int i) {
  double* c = C + (size_t)i * n; fill(c, c + n, 0.0);
  for (int k = 0; k < n; k++) {
    double a = A[(size_t)i * n + k]; const double* b = B + (size_t)k * n;
    for (int j = 0; j < n; j++) c[j] += a * b[j];
  }
}
static void tileK(const double* A, const double* B, double* C, int n, int b, int ii, int jj) {
  for (int i = ii; i < ii + b; i++) { double* c = C + (size_t)i * n; for (int j = jj; j < jj + b; j++) c[j] = 0; }
  for (int kk = 0; kk < n; kk += b)
    for (int i = ii; i < ii + b; i++) {
      double* c = C + (size_t)i * n;
      for (int k = kk; k < kk + b; k++) {
        double a = A[(size_t)i * n + k]; const double* bb = B + (size_t)k * n;
        for (int j = jj; j < jj + b; j++) c[j] += a * bb[j];
      }
    }
}
static void multiply(const Cfg& c, const double* A, const double* B, double* C, int n) {
  int b = min(c.tile, n), T = n / b, NT = T * T, ch = max(1, c.chunk);
  fill(g_cnt, g_cnt + 8 * 1024, 0L);
  omp_set_num_threads(c.threads);
  if (c.algo == "seq") { for (int i = 0; i < n; i++) rowK(A, B, C, n, i); g_cnt[0] = n; }
  else if (c.algo == "blocked_seq") { for (int t = 0; t < NT; t++) tileK(A, B, C, n, b, (t / T) * b, (t % T) * b); g_cnt[0] = NT; }
  else if (c.algo == "omp") {
    if (c.sched == "static") {
#pragma omp parallel for schedule(static)
      for (int i = 0; i < n; i++) { rowK(A, B, C, n, i); g_cnt[omp_get_thread_num() * 8]++; }
    } else if (c.sched == "dynamic") {
#pragma omp parallel for schedule(dynamic, ch)
      for (int i = 0; i < n; i++) { rowK(A, B, C, n, i); g_cnt[omp_get_thread_num() * 8]++; }
    } else {
#pragma omp parallel for schedule(guided)
      for (int i = 0; i < n; i++) { rowK(A, B, C, n, i); g_cnt[omp_get_thread_num() * 8]++; }
    }
  } else {  // blocked_omp: tiles of C are the parallel work items
    if (c.sched == "static") {
#pragma omp parallel for schedule(static)
      for (int t = 0; t < NT; t++) { tileK(A, B, C, n, b, (t / T) * b, (t % T) * b); g_cnt[omp_get_thread_num() * 8]++; }
    } else if (c.sched == "dynamic") {
#pragma omp parallel for schedule(dynamic, ch)
      for (int t = 0; t < NT; t++) { tileK(A, B, C, n, b, (t / T) * b, (t % T) * b); g_cnt[omp_get_thread_num() * 8]++; }
    } else {
#pragma omp parallel for schedule(guided)
      for (int t = 0; t < NT; t++) { tileK(A, B, C, n, b, (t / T) * b, (t % T) * b); g_cnt[omp_get_thread_num() * 8]++; }
    }
  }
}

// ---- correctness: Freivalds check  C*x == A*(B*x)  (O(n^2), valid for every n) ----
static double verify(const V& A, const V& B, const V& C, int n) {
  V x(n), y(n), z(n), w(n);
  for (int i = 0; i < n; i++) x[i] = 1.0 + (i * 37 % 101) / 101.0;
  auto mv = [n](const V& M, const V& v, V& out) {
    for (int i = 0; i < n; i++) { double s = 0; for (int j = 0; j < n; j++) s += M[(size_t)i * n + j] * v[j]; out[i] = s; }
  };
  mv(B, x, y); mv(A, y, z); mv(C, x, w);
  double m = 0, d = 0;
  for (int i = 0; i < n; i++) { m = max(m, fabs(z[i])); d = max(d, fabs(z[i] - w[i])); }
  return d / (m + 1e-300);
}
static void gen(int n, V& A, V& B, V& C) {
  mt19937 g(42); uniform_real_distribution<double> u(0.0, 1.0);
  A.assign((size_t)n * n, 0); B.assign((size_t)n * n, 0); C.assign((size_t)n * n, 0);
  for (auto& v : A) v = u(g);
  for (auto& v : B) v = u(g);
}
static Res measure(const Cfg& c0, int n, int reps, const V& A, const V& B, V& C) {
  Cfg c = c0; c.threads = max(1, min(256, c.threads)); if (c.algo == "seq" || c.algo == "blocked_seq") c.threads = 1;
  Res r; r.n = n; r.c = c; r.reps = reps;
  if (n <= 512) multiply(c, A.data(), B.data(), C.data(), n);  // warm-up
  vector<double> t;
  for (int i = 0; i < reps; i++) {
    double w0 = omp_get_wtime(); multiply(c, A.data(), B.data(), C.data(), n); t.push_back((omp_get_wtime() - w0) * 1e3);
  }
  sort(t.begin(), t.end());
  r.mn = t[0]; r.med = (t.size() % 2) ? t[t.size() / 2] : 0.5 * (t[t.size() / 2 - 1] + t[t.size() / 2]);
  r.gflops = 2.0 * n * (double)n * n / (r.med * 1e6);
  r.err = verify(A, B, C, n); r.ok = r.err < 1e-8;
  for (int i = 0; i < c.threads; i++) r.rows.push_back(g_cnt[i * 8]);
  return r;
}
static void speed(Res& r, double seq_ms) { r.speedup = seq_ms / r.med; r.eff = r.speedup / r.c.threads; }

// ---- JSON / CSV ----
static string js(const Res& r) {
  ostringstream o; o.precision(6); o << fixed;
  o << "{\"n\":" << r.n << ",\"label\":\"" << label(r.c) << "\",\"algo\":\"" << r.c.algo << "\",\"sched\":\""
    << ((r.c.algo == "omp" || r.c.algo == "blocked_omp") ? r.c.sched : "none") << "\",\"threads\":" << r.c.threads
    << ",\"tile\":" << (isBlk(r.c) ? min(r.c.tile, r.n) : 0) << ",\"reps\":" << r.reps << ",\"median_ms\":" << r.med
    << ",\"min_ms\":" << r.mn << ",\"gflops\":" << r.gflops << ",\"speedup\":" << r.speedup << ",\"efficiency\":" << r.eff
    << ",\"max_rel_err\":" << scientific << r.err << fixed << ",\"correct\":" << (r.ok ? "true" : "false") << ",\"thread_rows\":[";
  for (size_t i = 0; i < r.rows.size(); i++) o << (i ? "," : "") << r.rows[i];
  o << "]}"; return o.str();
}
static string csvRow(const Res& r) {
  ostringstream o; o.precision(6); o << fixed;
  o << r.n << "," << label(r.c) << "," << r.c.algo << "," << ((r.c.algo == "omp" || r.c.algo == "blocked_omp") ? r.c.sched : "none") << ","
    << r.c.threads << "," << (isBlk(r.c) ? min(r.c.tile, r.n) : 0) << "," << r.reps << "," << r.med << "," << r.mn << ","
    << r.gflops << "," << r.speedup << "," << r.eff << "," << (r.ok ? 1 : 0); return o.str();
}
static const char* CSVH = "n,label,algo,sched,threads,tile,reps,median_ms,min_ms,gflops,speedup,efficiency,correct";
static string hw() {
  ostringstream o;
  o << "{\"logical_processors\":" << omp_get_num_procs() << ",\"omp_max_threads\":" << omp_get_max_threads() << ",\"openmp_version\":" << _OPENMP
#if defined(_MSC_VER)
    << ",\"compiler\":\"MSVC " << _MSC_VER << "\""
#elif defined(__clang__)
    << ",\"compiler\":\"clang " << __clang_major__ << "\""
#elif defined(__GNUC__)
    << ",\"compiler\":\"GCC " << __GNUC__ << "." << __GNUC_MINOR__ << "\""
#endif
    << "}";
  return o.str();
}

// ---- argument helpers ----
static string gs(const Args& a, const string& k, const string& d) { auto i = a.find(k); return i == a.end() ? d : i->second; }
static int gi(const Args& a, const string& k, int d) { auto i = a.find(k); return i == a.end() ? d : atoi(i->second.c_str()); }
static double gd(const Args& a, const string& k, double d) { auto i = a.find(k); return i == a.end() ? d : atof(i->second.c_str()); }
static vector<int> il(const string& s) { vector<int> v; stringstream ss(s); string t; while (getline(ss, t, ',')) if (!t.empty()) v.push_back(atoi(t.c_str())); return v; }
static vector<int> defThreads() {
  int h = omp_get_num_procs(); vector<int> v; for (int t = 1; t <= h; t *= 2) v.push_back(t);
  if (v.back() != h) v.push_back(h); return v;
}

// ---- commands ----
static int cmdBench(const Args& a) {
  int n = gi(a, "n", 512), reps = gi(a, "reps", 3);
  Cfg c; c.algo = gs(a, "algo", "omp"); c.sched = gs(a, "sched", "static"); c.threads = gi(a, "threads", omp_get_num_procs()); c.tile = gi(a, "tile", 64); c.chunk = gi(a, "chunk", 1);
  V A, B, C; gen(n, A, B, C);
  Res r = measure(c, n, reps, A, B, C); double seq = gd(a, "seq_ms", 0);
  if (c.algo == "seq") seq = r.med;
  else if (seq <= 0) { Cfg s; s.algo = "seq"; seq = measure(s, n, reps, A, B, C).med; }
  speed(r, seq);
  printf("{\"result\":%s,\"seq_ms\":%.6f}\n", js(r).c_str(), seq); return r.ok ? 0 : 2;
}
static int cmdSweep(const Args& a) {
  vector<int> sizes = il(gs(a, "sizes", "128,256,512,1024")), tiles = il(gs(a, "tiles", "16,32,64,128")), TL = a.count("threads_list") ? il(a.at("threads_list")) : defThreads();
  int reps = gi(a, "reps", 3); string out = gs(a, "out", "results");
  vector<Res> rows;
  for (int n : sizes) {
    V A, B, C; gen(n, A, B, C); Cfg s; s.algo = "seq"; Res sr = measure(s, n, reps, A, B, C); speed(sr, sr.med); rows.push_back(sr);
    fprintf(stderr, "n=%d seq=%.2f ms\n", n, sr.med);
    auto add = [&](Cfg c) { Res r = measure(c, n, reps, A, B, C); speed(r, sr.med); rows.push_back(r); fprintf(stderr, "  %s T=%d tile=%d: %.2f ms\n", label(c).c_str(), c.threads, c.tile, r.med); };
    for (string sc : {"static", "dynamic", "guided"}) for (int t : TL) { Cfg c; c.algo = "omp"; c.sched = sc; c.threads = t; add(c); }
    for (int b : tiles) if (b <= n) {
      Cfg c; c.algo = "blocked_seq"; c.tile = b; add(c);
      for (int t : TL) { Cfg d; d.algo = "blocked_omp"; d.sched = "dynamic"; d.threads = t; d.tile = b; add(d); }
    }
  }
  ofstream cf(out + "/results.csv"), jf(out + "/results.json");
  cf << CSVH << "\n"; jf << "{\"hardware\":" << hw() << ",\"rows\":[";
  for (size_t i = 0; i < rows.size(); i++) { cf << csvRow(rows[i]) << "\n"; jf << (i ? ",\n" : "\n") << js(rows[i]); }
  jf << "\n]}\n"; printf("{\"rows\":%zu,\"csv\":\"%s/results.csv\"}\n", rows.size(), out.c_str());
  for (auto& r : rows) if (!r.ok) return 2;
  return 0;
}
static int cmdAdapt(const Args& a) {
  int n = gi(a, "n", 512), reps = gi(a, "reps", 3), T = gi(a, "threads", omp_get_num_procs()), pn = min(n, 512), tr = min(reps, 3);
  vector<int> tl = {T}; if (T >= 2) tl.push_back(T / 2);
  V A, B, C; gen(pn, A, B, C);
  double t0 = omp_get_wtime(); vector<Res> cand;
  for (int t : tl) for (string sc : {"static", "dynamic", "guided"}) {
    Cfg c; c.algo = "omp"; c.sched = sc; c.threads = t; cand.push_back(measure(c, pn, tr, A, B, C));
    for (int b : {16, 32, 64, 128}) { Cfg d; d.algo = "blocked_omp"; d.sched = sc; d.threads = t; d.tile = b; cand.push_back(measure(d, pn, tr, A, B, C)); }
  }
  int bi = -1; for (size_t i = 0; i < cand.size(); i++) if (cand[i].ok && (bi < 0 || cand[i].med < cand[bi].med)) bi = (int)i;
  double tuning = (omp_get_wtime() - t0) * 1e3; Cfg best = cand[bi].c;
  gen(n, A, B, C);
  Cfg s; s.algo = "seq"; double seq = gd(a, "seq_ms", 0); if (seq <= 0) seq = measure(s, n, reps, A, B, C).med;
  Res fin = measure(best, n, reps, A, B, C); speed(fin, seq);
  vector<Cfg> fx(4); fx[0].algo = "seq"; fx[1].sched = "static"; fx[1].threads = T; fx[2].sched = "dynamic"; fx[2].threads = T;
  fx[3].algo = "blocked_omp"; fx[3].sched = "static"; fx[3].threads = T; fx[3].tile = 64;
  ostringstream o; o.precision(6); o << fixed;
  o << "{\"n\":" << n << ",\"probe_n\":" << pn << ",\"candidates_tested\":" << cand.size() << ",\"tuning_ms\":" << tuning << ",\"seq_ms\":" << seq
    << ",\"best_probe\":" << js(cand[bi]) << ",\"final\":" << js(fin) << ",\"total_adaptive_ms\":" << tuning + fin.med << ",\"candidates\":[";
  for (size_t i = 0; i < cand.size(); i++) o << (i ? "," : "") << js(cand[i]);
  o << "],\"fixed\":[";
  for (size_t i = 0; i < fx.size(); i++) {
    Res r = measure(fx[i], n, reps, A, B, C); speed(r, seq);
    o << (i ? "," : "") << "{\"result\":" << js(r) << ",\"adaptive_final_speedup_over_this\":" << r.med / fin.med << ",\"adaptive_total_speedup_over_this\":" << r.med / (tuning + fin.med) << "}";
  }
  o << "]}"; puts(o.str().c_str()); return fin.ok ? 0 : 2;
}
static int cmdSelf() {
  int n = 128, fails = 0, maxUsed = 0; V A, B, C, R; gen(n, A, B, C); R = C;
  Cfg s; s.algo = "seq"; multiply(s, A.data(), B.data(), R.data(), n);
  for (string al : {"omp", "blocked_seq", "blocked_omp"}) for (string sc : {"static", "dynamic", "guided"}) for (int b : {16, 32, 64, 128}) for (int t : {1, 4}) {
    Cfg c; c.algo = al; c.sched = sc; c.tile = b; c.threads = t; multiply(c, A.data(), B.data(), C.data(), n);
    double d = 0; for (size_t i = 0; i < C.size(); i++) d = max(d, fabs(C[i] - R[i]));
    int used = 0; for (int i = 0; i < 1024; i++) if (g_cnt[i * 8]) used++;
    if (t == 4 && al != "blocked_seq") maxUsed = max(maxUsed, used);
    if (d > 1e-9 || verify(A, B, C, n) > 1e-8) { fails++; printf("FAIL %s %s tile=%d T=%d diff=%g\n", al.c_str(), sc.c_str(), b, t, d); }
  }
  printf("{\"failures\":%d,\"max_threads_used_with_4_requested\":%d}\n", fails, maxUsed); return fails ? 1 : 0;
}
int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: engine info|bench|sweep|adapt|selftest [--key value]\n"); return 1; }
  string cmd = argv[1]; Args a;
  for (int i = 2; i + 1 < argc; i += 2) a[string(argv[i]).substr(2)] = argv[i + 1];
  if (cmd == "info") { puts(hw().c_str()); return 0; }
  if (cmd == "bench") return cmdBench(a);
  if (cmd == "sweep") return cmdSweep(a);
  if (cmd == "adapt") return cmdAdapt(a);
  if (cmd == "selftest") return cmdSelf();
  fprintf(stderr, "unknown command\n"); return 1;
}
