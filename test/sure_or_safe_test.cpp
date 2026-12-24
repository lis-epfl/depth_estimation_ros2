// Test of the cloud rule of the networks that give every value a probability (sure_or_safe.hpp) on made-up windows: no ROS, no GPU.   sure_or_safe_test
// One line per check; the exit code is the number of checks that failed.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "depth_estimation_ros2/sure_or_safe.hpp"

using namespace depth_estimation;

namespace {

int failed = 0;
void Check(bool ok, const char* what) {
  std::printf("%s  %s\n", ok ? "ok    " : "FAILED", what);
  failed += !ok;
}

constexpr int kH = 40, kW = 40;
constexpr float kQ = 18.f;                                                     // q = 18 / range
float Code(bool fair, float ratio) { return kSafeStep * ((fair ? 1.f : 0.f) + ratio); }      // as in direct_stages.cu

struct Window {
  std::vector<float> q, tr, point, stop;
  std::vector<uint8_t> st, use;
  explicit Window(float range) : q(kH * kW, kQ / range), tr(kH * kW, 0.95f), point(kH * kW), stop(kH * kW), st(kH * kW, 1), use(kH * kW) {}      // sure readings of a wall
  static int At(int r, int c) { return r * kW + c; }
  void Unsure(int r, int c, float range, float safe, bool fair) { q[At(r, c)] = kQ / range; tr[At(r, c)] = Code(fair, safe / range); }
  void Run(const SureRule& p) {
    std::vector<float> scratch[2], fill;
    std::vector<uint8_t> from;
    SureOrSafe(kH, kW, kQ, q.data(), st.data(), tr.data(), p, kQ / 40.f, kQ / 0.3f, scratch, point.data(), stop.data(), use.data(), &fill, &from);
  }
  float Point(int r, int c) const { const float v = point[At(r, c)]; return v > 0 ? kQ / v : 0; }                      // range [m], 0 = none
  float Stop(int r, int c) const { const float v = stop[At(r, c)]; return v > 0 ? kQ / v : 0; }
};
bool Near(float a, float b) { return std::fabs(a - b) < 0.01f * b; }

}  // namespace

int main() {
  SureRule rule, alone = rule, free = rule;
  alone.company = 0;                                                           // every stop stays where it is
  free.company = 0;
  free.around = 0;                                                             // ... and the surfaces beside it do not matter
  {
    Window w(5.f);
    w.Run(rule);
    bool all = true;
    for (int i = 0; i < kH * kW; ++i) all &= Near(kQ / w.point[i], 5.f) && w.stop[i] == 0.f && w.use[i] == 1;
    Check(all, "sure readings are points at their place, without stops");
  }
  {
    Window w(5.f);
    w.Unsure(20, 20, 6.f, 2.f, false);
    w.Run(free);
    Check(w.Point(20, 20) == 0 && Near(w.Stop(20, 20), 2.f) && w.use[Window::At(20, 20)] == 2, "an unsure pixel marks nothing and stops at its safe value");
    w.Run(rule);
    Check(Near(w.Stop(20, 20), 5.f / 1.1f), "a stop far in front of everything around it moves back to its neighbours");
  }
  {
    Window w(5.f);
    for (int r = 17; r < 24; ++r) for (int c = 17; c < 24; ++c) w.Unsure(r, c, 6.f, 2.f, false);
    w.Run(rule);
    Check(Near(w.Stop(20, 20), 2.f), "stops that stand together stay");
    Check(w.Stop(20, 20) > 0 && w.Point(20, 20) == 0, "... and mark nothing");
  }
  for (const bool fair : {false, true}) {                                                            // the same inside 4 m, where fair readings mark
    Window w(5.f);
    for (int r = 17; r < 24; ++r) for (int c = 17; c < 24; ++c) w.Unsure(r, c, 3.f, 2.f, fair);
    w.Run(rule);
    Check(Near(w.Stop(20, 20), 2.f) && (fair ? Near(w.Point(20, 20), 3.f) : w.Point(20, 20) == 0), fair ? "fair readings nearer than 4 m that agree mark, with their stops in front of them" : "unsure readings nearer than 4 m mark nothing, however many agree");
  }
  for (const int others : {9, 10}) {                                        // company: so many of the 24 neighbours, counted one by one
    Window w(5.f);
    w.Unsure(20, 20, 6.f, 2.f, false);
    for (int k = 0, n = 0; n < others; ++k) if (k != 12) { w.Unsure(18 + k / 5, 18 + k % 5, 6.f, 2.f, false); ++n; }
    w.Run(rule);
    Check(Near(w.Stop(20, 20), others < 10 ? 5.f / 1.1f : 2.f), others < 10 ? "a stop with nine others as near moves back" : "... with ten it stays");
  }
  {
    Window w(5.f);
    for (int r = 0; r < kH; ++r) for (int c = 23; c < 26; ++c) w.q[Window::At(r, c)] = kQ / 3.f;     // a post beside uncertain pixels
    for (int r = 18; r < 23; ++r) for (int c = 18; c < 23; ++c) w.Unsure(r, c, 6.f, 4.9f, false);
    w.Run(alone);
    const float near = w.Stop(20, 20);
    w.Run(free);
    Check(near < 3.1f && Near(w.Stop(20, 20), 4.9f), "beside a nearer surface the ray ends at that surface");
  }
  {
    Window w(5.f);
    for (int r = 19; r < 23; ++r) for (int c = 19; c < 23; ++c) w.Unsure(r, c, 2.f, 1.8f, true);     // sixteen fair readings in a block: the one at (20, 20) has fifteen that agree
    w.Run(alone);
    Check(w.Point(20, 20) == 0 && Near(w.Stop(20, 20), 1.8f), "a fair reading that fifteen neighbours confirm does not mark");
    w.Unsure(18, 20, 2.f, 1.8f, true);                                                               // a seventeenth, among the 24 neighbours of (20, 20)
    w.Run(alone);
    Check(Near(w.Point(20, 20), 2.f) && w.use[Window::At(20, 20)] == 4, "... and with sixteen it does");
    Check(Near(w.Stop(20, 20), 1.8f), "... its stop in front of it stays");
  }
  {
    Window w(9.f);
    for (int r = 15; r < 26; ++r) for (int c = 15; c < 26; ++c) w.Unsure(r, c, 5.f, 4.8f, true);
    w.Run(rule);
    Check(w.Point(20, 20) == 0 && w.Stop(20, 20) > 0, "a fair reading farther than 4 m never marks");
  }
  {
    Window w(5.f);
    w.tr[Window::At(20, 20)] = 0.f;                                                                  // the camera's half of a pair that the other camera does not see
    for (int r = 0; r < kH; ++r) w.q[Window::At(r, 26)] = kQ / 3.f;                                  // a pole 6 pixels beside it
    w.Run(free);
    Check(w.Point(20, 20) == 0 && Near(w.Stop(20, 20), 3.f), "a pixel without a reading of its own stops at the nearest value beside it");
  }
  {
    Window w(5.f);
    for (int r = 17; r < 24; ++r) for (int c = 17; c < 24; ++c) w.Unsure(r, c, 50.f * 2.f, 2.f, r > 20);        // "infinitely far", but only up to 2 m sure to be free: direct_stages.cu writes such a reading at 50 times the safe distance
    w.Run(rule);
    Check(w.Point(19, 20) == 0 && w.Point(22, 20) == 0 && Near(w.Stop(19, 20), 2.f) && Near(w.Stop(22, 20), 2.f), "an uncertain reading of the open sky stops at its safe value");
  }
  {
    Window w(5.f);
    for (int r = 10; r < 30; ++r) for (int c = 10; c < 30; ++c) { w.q[Window::At(r, c)] = 0.f; w.tr[Window::At(r, c)] = Code(false, 0.f); }        // free up to infinity, the network says
    w.Run(alone);
    Check(w.Point(20, 20) == 0 && w.Stop(20, 20) == 0, "the open sky that is sure to be free has neither a point nor a stop");
  }
  {
    Window sky(50.f), wall(5.f);                                                                     // (farther than the upper range limit: no point)
    for (Window* w : {&sky, &wall}) {
      for (int r = 0; r < kH; ++r) for (int c = 20; c < 22; ++c) w->Unsure(r, c, 6.f, 2.f, false);     // a thin line, two pixels wide
      w->Run(rule);
    }
    Check(Near(sky.Stop(20, 20), 2.f), "a thin uncertain line in front of the open sky keeps its stops");
    Check(wall.Stop(20, 20) > 0 && wall.Stop(20, 20) < 5.f, "... in front of a wall they stand in front of the wall");
  }
  {
    Window w(5.f);
    for (int c = 0; c < kW; ++c) { w.st[Window::At(0, c)] = 2; w.q[Window::At(0, c)] = kQ / 1.5f; w.tr[Window::At(0, c)] = 0.f; }        // a row at the border of the view that is filled from uncertain ones: it holds their safe values
    w.Run(free);
    Check(w.Point(0, 20) == 0 && Near(w.Stop(0, 20), 1.5f), "a filled pixel stops at the value it was given");
  }
  Check(Near(SafeRatio(1, Code(true, 0.02f)), 0.02f) && Near(SafeRatio(1, Code(false, 0.02f)), 0.02f) && Near(SafeRatio(1, Code(false, 1.f)), 1.f) && Near(SafeRatio(1, Code(true, 1.f)), 1.f), "... at the ends of its range as well");
  Check(Near(SafeRatio(1, Code(true, 0.4f)), 0.4f) && Near(SafeRatio(1, Code(false, 0.4f)), 0.4f) && SafeRatio(2, 0.1f) == 1.f, "the code of the trust is read as it was written");
  std::printf("%d failed\n", failed);
  return failed;
}
