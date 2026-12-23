// Test of the rule of max_rate_auto (map_pace.hpp, rate_limit.hpp) with simulated map builders and simulated time: no ROS, no GPU.   map_pace_test
// One line per check; the exit code is the number of checks that failed.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <functional>
#include <queue>
#include <random>
#include <string>
#include <vector>

#include "depth_estimation_ros2/map_pace.hpp"
#include "depth_estimation_ros2/rate_limit.hpp"

using namespace depth_estimation;

namespace {

int failed = 0;

void Check(bool ok, const char* what, const std::string& numbers) {
  std::printf("%s  %s: %s\n", ok ? "PASS" : "FAIL", what, numbers.c_str());
  failed += !ok;
}

template <typename... A>
std::string Text(const char* f, A... a) {
  char s[400];
  std::snprintf(s, sizeof s, f, a...);
  return s;
}

// A map builder like the fleet's: it takes the clouds one after the other from a queue that keeps the newest ones, and publishes a map at the end of each
struct Builder {
  std::function<double(double)> ms = [](double) { return 19.0; };              // for a cloud that it begins at this time [s]
  std::function<bool(double)> no_map = [](double) { return false; };           // it leaves this cloud out, at once (no pose)
  double timer_hz = 0, timer_from = 0.098;                                     // > 0: maps at this rate instead, whatever the clouds do
  double gone_from = 1e9, gone_to = 1e9;                                       // it does not run
  size_t queue = 10;
  double there_ms = 2.5, back_ms = 0.5;                                        // the way of a cloud to it, the way of a map back
};
struct Setup {
  double rate = 30, max_rate = 15, seconds = 30, work_ms = 39;                 // image sets per second; from the complete set to its cloud
  std::function<double(double)> network_ms = [](double) { return 24.0; };      // ... of which the network's time at this moment [s]
  bool automatic = true;
  double cured_from = 0;                                                       // from then on the builder says that its fault is cured [s]
};
struct Cloud { double stamp, out, map; size_t waiting; };                      // [s]; map < 0: none. waiting: clouds in the builder's queue when this one has come, without the one in work
struct Run {
  std::vector<Cloud> clouds;
  std::vector<double> begins;                                                  // when every set began
  int lost = 0;                                                                // clouds that the full queue threw away
  double PerSecond(double from, double to) const { return std::count_if(clouds.begin(), clouds.end(), [&](const Cloud& c) { return c.out >= from && c.out < to; }) / (to - from); }
  size_t Waiting(double from = 0, double to = 1e9) const { size_t n = 0; for (const Cloud& c : clouds) if (c.out >= from && c.out < to) n = std::max(n, c.waiting); return n; }
  double Age(double from, double to, double share) const {                     // of the maps, when they come out [ms]; share 0.5 = median, 1 = largest
    std::vector<double> a;
    for (const Cloud& c : clouds) if (c.map >= from && c.map < to) a.push_back(1e3 * (c.map - c.stamp));
    std::sort(a.begin(), a.end());
    return a.empty() ? -1 : a[static_cast<size_t>(share * static_cast<double>(a.size() - 1))];
  }
};

Run Fly(const Builder& b, const Setup& s) {
  enum Kind { kSet, kCloud, kDone, kTimer, kMap };
  struct Event { double t; Kind kind; double x; bool operator<(const Event& o) const { return t > o.t; } };
  std::priority_queue<Event> events;
  std::mt19937 rnd(1);
  std::normal_distribution<double> late(0, 0.004);                             // the fourth image comes 49 ms after the stamp, some sets up to 18 ms later (as measured in flight)
  for (int i = 0; i < s.seconds * s.rate; ++i) events.push({i / s.rate + 0.049 + std::min(0.018, std::abs(late(rnd))), kSet, i / s.rate});
  if (b.timer_hz > 0) for (double t = b.timer_from; t < s.seconds; t += 1 / b.timer_hz) events.push({t, kTimer, 0});
  MapPace pace;
  RateLimit limit;
  limit.Set(s.max_rate);
  Run run;
  std::deque<size_t> waiting;
  int in_work = -1;
  bool every = false, allowed = false;
  const auto ns = [](double t) { return static_cast<int64_t>(t * 1e9) + 1000000000; };
  const auto next = [&](double t) {                                            // the builder takes the next cloud
    in_work = -1;
    while (!waiting.empty() && in_work < 0) {
      const size_t c = waiting.front();
      waiting.pop_front();
      if (b.no_map(t)) continue;
      in_work = static_cast<int>(c);
      events.push({t + 1e-3 * b.ms(t), kDone, static_cast<double>(c)});
    }
  };
  while (!events.empty()) {
    const Event e = events.top();
    events.pop();
    const bool gone = e.t >= b.gone_from && e.t < b.gone_to;
    if (!allowed && e.t >= s.cured_from) { pace.Allow(); allowed = true; }
    if (e.kind == kSet) {                                                      // as in the node: Offer()
      pace.Set(ns(e.x));
      if (!(s.automatic && pace.Every(ns(e.t))) && (!limit.Wants(ns(e.x)) || (s.automatic && pace.LeaveOut()))) continue;
      limit.Used(ns(e.x));
      events.push({e.t + 1e-3 * s.work_ms, kCloud, e.x});
    } else if (e.kind == kCloud) {
      pace.Sent(ns(e.t), s.network_ms(e.t));
      run.clouds.push_back({e.x, e.t, -1, 0});
      if (gone || b.timer_hz > 0) { waiting.clear(); in_work = -1; continue; }
      waiting.push_back(run.clouds.size() - 1);
      if (in_work < 0) next(e.t + 1e-3 * b.there_ms);
      if (waiting.size() > b.queue) { waiting.pop_front(); ++run.lost; }
      run.clouds.back().waiting = waiting.size();
    } else if (e.kind == kDone) {
      if (gone || in_work != static_cast<int>(e.x)) continue;
      run.clouds[static_cast<size_t>(e.x)].map = e.t;
      events.push({e.t + 1e-3 * b.back_ms, kMap, 0});
      next(e.t);
    } else {
      pace.Map(ns(e.t));
    }
    if (pace.Now().every && !every) run.begins.push_back(e.t);
    every = pace.Now().every;
  }
  return run;
}

}  // namespace

int main() {
  // 1. Fast enough: every set, no cloud lost, no map later than with max_rate 0
  for (const double ms : {9.0, 19.0, 23.0}) {
    Builder b;
    b.ms = [ms](double) { return ms; };
    Setup s, all;
    all.max_rate = 0;
    const Run r = Fly(b, s), a = Fly(b, all);
    Check(r.PerSecond(3, 30) > 29.5 && r.lost == 0 && r.Waiting() <= a.Waiting() && r.begins.size() == 1 && r.Age(3, 30, 1) < a.Age(3, 30, 1) + 1, Text("%.0f ms per cloud", ms).c_str(),
          Text("%.1f clouds per second from 3 s on, every set after %.1f s, largest age of a map %.0f ms (max_rate 0: %.0f)", r.PerSecond(3, 30), r.begins.empty() ? -1 : r.begins[0], r.Age(3, 30, 1), a.Age(3, 30, 1)));
  }
  // 2. Too slow: as with max_rate alone
  for (const double ms : {32.0, 40.0, 46.0, 57.0}) {
    Builder b;
    b.ms = [ms](double) { return ms; };
    Setup s, old;
    old.automatic = false;
    const Run r = Fly(b, s), o = Fly(b, old);
    Check(r.begins.empty() && r.clouds.size() == o.clouds.size() && r.Waiting() == o.Waiting(), Text("%.0f ms per cloud", ms).c_str(),
          Text("%.1f clouds per second, never every set, at most %zu waiting, age %.0f ms", r.PerSecond(0, 30), r.Waiting(), r.Age(3, 30, 1)));
  }
  // 3. It gets slower in flight, and fast again: soon after the begin of the full rate (then the next one is judged for longer), and later
  for (const double from : {7.0, 14.0}) for (const double ms : {32.0, 40.0, 57.0}) {
    const double to = from + 6;
    Builder b;
    b.ms = [ms, from, to](double t) { return t < from || t >= to ? 19.0 : ms; };
    const Run r = Fly(b, Setup());
    double back = -1;                                                          // from then on the clouds have the distance of max_rate
    for (size_t i = 1; i < r.clouds.size(); ++i) if (r.clouds[i].out < to && r.clouds[i].out - r.clouds[i - 1].out < 0.045) back = r.clouds[i].out - from;
    Check(back < 0.5 && r.Waiting(from, to) <= 3 && r.Age(0, 40, 1) < 250 && r.lost == 0 && r.begins.size() == 2 && r.begins[1] - to < 5, Text("19 -> %.0f -> 19 ms per cloud", ms).c_str(),
          Text("max_rate %.2f s after it got slower, largest age of a map %.0f ms, at most %zu waiting; every set again %.1f s after it got fast", back, r.Age(0, 40, 1), r.Waiting(from, to), r.begins.size() > 1 ? r.begins[1] - to : -1));
  }
  // 4. No map builder; one that ends and comes back
  {
    Builder b;
    b.gone_from = 0;
    const Run none = Fly(b, Setup());
    b.gone_from = 10;
    b.gone_to = 18;
    const Run r = Fly(b, Setup());
    Check(none.begins.empty() && std::abs(none.PerSecond(0, 30) - 15) < 0.2, "no map builder", Text("%.1f clouds per second", none.PerSecond(0, 30)));
    Check(std::abs(r.PerSecond(10.3, 18) - 15) < 0.3 && r.begins.size() == 2 && r.begins[1] < 25, "it ends and starts again",
          Text("%.1f clouds per second without it, every set %.1f s after it is back", r.PerSecond(10.3, 18), r.begins.size() > 1 ? r.begins[1] - 18 : -1));
  }
  // 5. Maps from a timer say nothing about the clouds. At exactly the rate of max_rate they look like answers: then only a few short tries
  for (const double hz : {5.0, 10.0, 14.99, 15.0, 15.01, 20.0, 30.0, 50.0}) {
    Builder b;
    b.timer_hz = hz;
    Setup s;
    s.seconds = 300;
    const Run r = Fly(b, s);
    Check(r.PerSecond(0, 300) < 15.4 && r.begins.size() <= 8, "maps from a timer", Text("%.2f per second: %.2f clouds per second, %zu tries in 5 minutes", hz, r.PerSecond(0, 300), r.begins.size()));
  }
  // 6. Clouds without a map
  {
    Builder b;
    int n = 0;
    b.no_map = [&n](double) { return ++n % 5 == 0; };
    const Run often = Fly(b, Setup());
    b.no_map = [](double t) { return t > 14 && t < 14.03; };
    const Run once = Fly(b, Setup());
    Check(often.begins.empty() && std::abs(often.PerSecond(0, 30) - 15) < 0.2, "every fifth cloud gets no map", Text("%.1f clouds per second", often.PerSecond(0, 30)));
    Check(once.PerSecond(17, 30) > 29 && once.begins.size() == 2, "one cloud gets no map", Text("every set again %.1f s later", once.begins.size() > 1 ? once.begins[1] - 14 : -1));
  }
  // 7. Single slow maps change nothing; the queue has room for them
  {
    Builder b;
    int n = 0;
    b.ms = [&n](double) { return ++n % 40 == 0 ? 60.0 : 19.0; };
    const Run r = Fly(b, Setup());
    Check(r.PerSecond(3, 30) > 28 && r.begins.size() == 1 && r.Waiting() <= 2, "60 ms for every 40th cloud", Text("%.1f clouds per second, at most %zu waiting", r.PerSecond(3, 30), r.Waiting()));
    std::mt19937 rnd(7);
    std::lognormal_distribution<double> spread(std::log(18.0), 0.18);          // 95 % below 24 ms
    b.ms = [&](double) { return spread(rnd); };
    Setup s;
    s.seconds = 600;
    const Run w = Fly(b, s);
    Check(w.PerSecond(3, 600) > 27 && w.Waiting() <= 2, "18 ms, 95 % below 24", Text("%.1f clouds per second in 10 minutes, at most %zu waiting", w.PerSecond(3, 600), w.Waiting()));
  }
  // 8. Fast enough at max_rate, too slow for every set (the processor has more to do then): the tries get rare
  {
    Builder b;
    std::deque<double> begun;
    b.ms = [&begun](double t) { begun.push_back(t); while (begun.front() < t - 0.3) begun.pop_front(); return begun.size() > 6 ? 45.0 : 22.0; };
    Setup s;
    s.seconds = 600;
    const Run r = Fly(b, s);
    Check(r.begins.size() <= 14 && r.Waiting() <= 3 && r.lost == 0, "22 ms at 15 clouds per second, 45 at 30", Text("%zu tries in 10 minutes, at most %zu waiting, largest age of a map %.0f ms", r.begins.size(), r.Waiting(), r.Age(0, 600, 1)));
  }
  // 9. As long per cloud as the time between two clouds at max_rate: a cloud that has waited all the time looks like a fast one
  for (const double ms : {66.0, 66.5, 66.7, 67.0, 70.0}) {
    Builder b;
    b.ms = [ms](double t) { return t < 5 ? 80.0 : ms; };                       // (some clouds wait from the start)
    Setup s, old;
    s.seconds = old.seconds = 300;
    old.automatic = false;
    const Run r = Fly(b, s), o = Fly(b, old);
    Check(r.begins.size() <= 7 && r.Age(20, 300, 0.5) < o.Age(20, 300, 0.5) + 250, Text("%.1f ms per cloud", ms).c_str(),
          Text("%zu tries in 5 minutes, age of the maps %.0f ms (max_rate alone: %.0f)", r.begins.size(), r.Age(20, 300, 0.5), o.Age(20, 300, 0.5)));
  }
  // 10. The limits follow the cameras: 25 sets per second, and a node that needs 14 ms instead of 39
  for (const double ms : {29.0, 37.0}) {
    Builder b;
    b.ms = [ms](double) { return ms; };
    Setup s;
    s.rate = 25;
    s.work_ms = 14;
    const Run r = Fly(b, s);
    Check(ms < 30 ? r.PerSecond(4, 30) > 24.5 : r.begins.empty(), Text("25 image sets per second, %.0f ms per cloud", ms).c_str(), Text("%.1f clouds per second", r.PerSecond(4, 30)));
  }
  // 11. The network itself is too slow for every set (a second look, a hot or shared graphics unit): max_rate, however fast the map builder is
  for (const double ms : {31.0, 33.0, 60.0}) {
    Setup s;
    s.network_ms = [ms](double) { return ms; };
    const Run r = Fly(Builder(), s);
    Check(ms < 31.5 ? r.PerSecond(3, 30) > 29.5 : r.begins.empty(), Text("the network needs %.0f ms per set", ms).c_str(), Text("%.1f clouds per second", r.PerSecond(3, 30)));
  }
  {
    Setup s;
    s.network_ms = [](double t) { return t > 14 && t < 20 ? 40.0 : t > 8 && t < 8.03 ? 90.0 : 24.0; };
    const Run r = Fly(Builder(), s);
    Check(r.PerSecond(8, 14) > 29 && r.PerSecond(14.6, 20) < 15.5 && r.begins.size() == 2 && r.begins[1] < 24, "the network: 24 ms, once 90, 40 ms for 6 s, 24 ms",
          Text("%.1f, %.1f clouds per second, every set again %.1f s after it is fast again", r.PerSecond(8, 14), r.PerSecond(14.6, 20), r.begins.size() > 1 ? r.begins[1] - 20 : -1));
  }
  // 12. One that is always a whole cloud behind: its map for the cloud before comes soon after the newest one, as from a fast one. Not even a short try
  for (const double way : {3.0, 10.0, 20.0, 30.0}) {
    size_t tries = 0, gaps = 0;
    double worst = 0;
    for (double ms = 44; ms < 66.4; ms += 0.5) for (const double spread : {0.0, 0.03}) {
      Builder b;
      std::mt19937 rnd(static_cast<unsigned>(10 * ms));
      std::normal_distribution<double> n(0, 1);
      b.ms = [&, ms, spread](double) { return ms * std::max(0.7, 1 + spread * n(rnd)); };
      b.there_ms = 0.8 * way;
      b.back_ms = 0.2 * way;
      Setup s, old;
      s.seconds = old.seconds = 300;
      old.automatic = false;
      const Run r = Fly(b, s);
      rnd.seed(static_cast<unsigned>(10 * ms));
      n.reset();
      const Run o = Fly(b, old);
      tries += r.begins.size();
      gaps = std::max(gaps, o.clouds.size() - std::min(o.clouds.size(), r.clouds.size()));
      worst = std::max(worst, r.Age(0, 1e9, 1) - o.Age(0, 1e9, 1));
    }
    Check(tries <= (way > 25) && gaps <= 12 && worst < (way > 25 ? 150 : 40), "44 to 66 ms per cloud, always one cloud behind",
          Text("way of a cloud and its map %.0f ms: %zu tries in 90 runs of 5 minutes, at most %zu clouds fewer in one, largest age of a map %+.0f ms", way, tries, gaps, worst));
  }
  // 13. A map builder with the fault that can end it in flight gets no more than max_rate, however fast it is; as soon as it says that it is cured, every set
  {
    Setup s;
    s.cured_from = 1e9;
    const Run never = Fly(Builder(), s);
    s.cured_from = 12;
    const Run later = Fly(Builder(), s);
    Check(never.begins.empty() && std::abs(never.PerSecond(0, 30) - 15) < 0.2, "fast, but its fault is not cured", Text("%.1f clouds per second", never.PerSecond(0, 30)));
    Check(later.begins.size() == 1 && later.begins[0] >= 12 && later.begins[0] < 12.3 && later.PerSecond(13, 30) > 29.5, "it says after 12 s that it is cured", Text("every set after %.1f s", later.begins.empty() ? -1 : later.begins[0]));
    MapPace p;                                                                 // another map builder has to say it again
    p.Allow();
    const auto fly = [&p](int64_t from) { for (int64_t i = 0; i < 120; ++i) { const int64_t t = from + i * 33333333; p.Set(t); if (i % 2 == 0 && !p.LeaveOut()) { p.Sent(t + 25000000, 24); p.Map(t + 45000000); } } };
    fly(1000000000);
    const bool before = p.Now().every;
    p.Nobody();
    fly(6000000000);
    const bool after = p.Now().every;
    p.Allow();
    fly(11000000000);
    Check(before && !after && p.Now().every, "another map builder", Text("every set: %s, after the change %s, when it has said it too %s", before ? "yes" : "no", after ? "yes" : "no", p.Now().every ? "yes" : "no"));
  }
  std::printf("%d checks failed\n", failed);
  return failed;
}
