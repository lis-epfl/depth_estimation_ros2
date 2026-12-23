// THE CALIBRATION ALARM: does the calibration file still fit the cameras? It only says so, it changes no depth value.
// With the right file a point of the world lies on the same row in the two rectified pictures of a stereo pair, whatever its distance. When a camera has
// been turned since the calibration (a hard landing, a camera taken off and put back), the rows no longer agree. The distances are wrong then too, by 10 %
// and more, and the network's trust stays as high as before; so the rows are the only thing on board that tells it.
//   Look()  one picture set, about once per second: at some places with texture and trust the row difference between the two pictures is measured (to about 0.1 pixel)
//   Judge() the last ten seconds: which small turns of the four cameras explain the row differences, and how large is the shift of the rows that they make?
//   Settle() what counts: the verdicts of several seconds have to agree
// A camera turned about its vertical axis moves the rows hardly at all, but the distances the most. For this there is a second look: near the axis of every camera both of its
// pairs see the same places, and such a turn makes one pair read too near and the other too far (yaw_limit_deg).
// A lens model is never exact near the edge of the lens: even a good file leaves row differences there, of up to 0.25 deg and the same for months. Turns explain
// little of them, so the alarm works without knowing them (limit_deg). A ROW MAP made right after the calibration takes them out and lets the alarm come a
// little earlier (map_limit_deg); the comparison without it goes on beside it, so that a map made with a wrong file cannot hide the fault.
// No ROS and no CUDA in here. One thread at a time.
#pragma once
#include <array>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "depth_estimation_ros2/direct_map.hpp"
#include "depth_estimation_ros2/rig_calibration.hpp"

namespace depth_estimation {

// The row differences that a good calibration file leaves, per pair as a smooth map over its window: 9 x 9 nodes 14 deg apart, from -56 to +56 deg.
struct RowMap {
  static constexpr int kN = 9, kNodes = kN * kN;
  std::array<std::array<double, kNodes>, 4> deg{}, support{};      // row difference [deg], and how many matches carry the node
  std::string rig;                                                 // CalibrationWatch::RigSum() of the calibration that it was made with
  int matches = 0, sets = 0;
  // Text file (YAML). Save: "" or what went wrong. Load: the same; a file that was not made by Save() is refused.
  std::string Save(const std::string& file, const std::string& calibration_file) const;
  std::string Load(const std::string& file);
};

class CalibrationWatch {
 public:
  struct Options {
    double limit_deg = 0.075;      // shift of the rows [deg] from which on the file does not fit any more (a fifth more when fewer than four pairs can be compared) ...
    double map_limit_deg = 0.070;  // ... and the same against the row map, if there is one
    double yaw_limit_deg = 0.18;   // shift of the disparities [deg] by the turns that explain the rows and the places seen by three cameras together: the limit for it
    int min_matches = 250;         // fewer in the window: no verdict
    int min_sets = 5;              // ... and from fewer picture sets than this as well
    double window_s = 10.0;        // [s] matches older than this are dropped
    double hold_s = 6.5;           // [s] so long all verdicts have to agree (at least min_sets of them) before they count: 8 looks at one per second
    int places = 120;              // places looked for in one set, a quarter of them in every pair (about half of them give a match)
    int tries = 6;                 // tries for each of them
    int shared_places = 60;        // places seen by three cameras looked for in one set, a quarter of them near the axis of every camera (about a fifth give a match); 0: none
    int min_shared = 40;           // fewer matches of them in the window: no verdict on the distances
    int rows = 12;                 // rows searched up and down (3.9 rows = 1 deg)
    float trust_min = 0.7f;        // the network's trust in the distance at such a place
    float texture_min = 4.0f;      // smaller eigenvalue of the grey gradient matrix there, (grey levels per pixel)^2
    uint32_t seed = 1;             // of the choice of the places
  };
  struct Match {
    double time = 0;               // of its set [s]
    int pair = 0;                  // 0 .. 3: cameras (pair, pair + 1)
    float phi_l = 0, al_l = 0;     // the place in the pair's left picture [rad]: angle along the baseline, angle of the row
    float phi_r = 0, al_r = 0;     // and in the right one
  };
  struct Shared {                  // a place near the axis of a camera, matched in both pairs of this camera
    double time = 0;
    Match a, b;                    // in the pair in which it is the left camera, and in the one in which it is the right camera
  };
  struct Fit {                     // small turns of the cameras against the row differences of the matches
    int matches = 0;
    std::array<int, 4> agree{};    // ... of every pair those that agree with each other (0: too few, or they do not: the pair is left out)
    double shift_deg = 0;          // rms over the matches of the row shift that the turns of the four cameras explain
    double rows_deg = 0;           // median size of the row differences as they are
    std::array<double, 12> turns{};   // these turns (body frame, rad; only their differences mean something)
    int camera = -1;               // the camera whose turn ALONE explains most ...
    double turn_deg = 0;           // ... the angle of this turn
    double share = 0, next = 0;    // ... the share (0..1) of the squared row differences that it removes, and that of the next best camera
    // Is it clear which camera it is? (right in all 164 alarms with outdated files for which this rule named one)
    bool clear() const { return share >= 0.7 && 1 - next >= 3 * (1 - share); }
    void Name(int k, double part, double turn);
  };
  struct Verdict {
    bool judged = false;           // false: too few matches (dark, blank, covered, just started): nothing is known
    bool alarm = false;            // one of the shifts is at or above its limit
    bool by_rows = true;           // ... and that of the rows is (or there is no alarm)
    bool with_map = false;         // the row map was used as well
    bool with_shared = false;      // there were enough places seen by three cameras
    double limit_deg = 0, map_limit_deg = 0, yaw_limit_deg = 0;    // the limits that held here
    int matches = 0, sets = 0, shared = 0;    // in the window
    std::array<int, 4> per_pair{};
    Fit plain, map;                // the row differences as they are; those that are left when the row map is taken off
    Fit both;                      // rows and places seen by three cameras together; here shift_deg is the shift of the DISPARITIES
    const Fit& fit() const { return !by_rows ? both : with_map ? map : plain; }     // the one to name a camera by
  };
  enum class Says { kNothing, kFits, kDoesNotFit };
  struct Counts {                  // of the last Look()
    int tried = 0, trusted = 0, textured = 0, matched = 0, shared = 0;
  };

  // keep[k]: body mask of camera k (CV_8UC1, camera resolution, 0 = masked out), or empty.
  CalibrationWatch(const RigCalib& rig, const std::array<cv::Mat, 4>& keep, const Options& opt);

  // Look() in two steps, so that the pictures are needed for a moment only.
  // images: the four pictures one behind the other, [4, height, width, channels] with 3 or 4 bytes per pixel (three colours in any order, then nothing or a filler);
  // q, state, trust: the pipeline's output for this set (F7Pipeline::Output). time: of the set, in seconds, not falling.
  void Take(const uint8_t* images, int channels, const float* q, const uint8_t* state, const float* trust, double time);
  // Compares what Take() has cut out. The number of matches that it added to matches().
  int Compare();
  int Look(const uint8_t* images, int channels, const float* q, const uint8_t* state, const float* trust, double time) {
    Take(images, channels, q, state, trust, time);
    return Compare();
  }
  Verdict Judge() const { return Judge(matches_, shared_); }
  Verdict Judge(const std::deque<Match>& matches, const std::deque<Shared>& shared = {}) const;
  // To be called with every verdict in turn, time as in Look(). The values of a good file scatter: on a drone with a poor lens model a single look is above a limit about once in half an
  // hour, but never for long. The answer stays until the verdicts of hold_s seconds say the other thing; looks without a verdict do not count.
  Says Settle(const Verdict& v, double time);
  Says says() const { return says_; }

  // The matches of the last window_s seconds; Add() is for tests and for matches that were stored
  const std::deque<Match>& matches() const { return matches_; }
  const std::deque<Shared>& shared() const { return shared_; }
  void Add(const Match& m) { matches_.push_back(m); }
  void Clear() { matches_.clear(); shared_.clear(); }
  const Counts& counts() const { return counts_; }
  const Options& options() const { return opt_; }

  // "" or why the map is not used (it belongs to another calibration)
  std::string UseMap(const RowMap& map);
  bool has_map() const { return !map_.rig.empty(); }
  // The row map of these matches (some thousand, spread over a flight)
  RowMap MakeMap(const std::vector<Match>& matches) const;
  // A checksum of the numbers of a calibration (cameras, lens terms, poses)
  static std::string RigSum(const RigCalib& rig);

 private:
  static constexpr int kW = 512, kH = 448;       // a pair's rectified pictures: 4.4 px/deg along the baseline, 3.91 rows per deg
  static constexpr int kHalf = 5;                // the compared patch: 11 x 11
  static constexpr int kSide = 2, kSideShared = 5;     // columns searched to either side of the place that the network's distance gives
  static constexpr int kLeft = 2 * kHalf + 3;    // the patch cut out on the left (one pixel more all around, for the gradients)
  static constexpr int kMostRows = 12;
  static constexpr int kFewest = 10;             // matches of a pair that have to agree with each other
  static constexpr int kRightMost = (2 * (kHalf + kMostRows + 3) + 1) * (2 * (kHalf + kSideShared + 3) + 1);
  struct Row;
  struct Place {
    int pair = 0, role = 0, x = 0, y = 0;        // the place in the picture of the pair's left (role 0) or right camera ...
    int xr = 0, side = kSide;                    // ... column of the middle of the patch cut out in the other picture, and the columns searched there
    float left[kLeft * kLeft];
    float right[kRightMost];
  };
  static int Wide(int side) { return 2 * (kHalf + side + 3) + 1; }             // size of the patch in the other picture
  int High() const { return 2 * (kHalf + opt_.rows + 3) + 1; }
  bool Cut(int pair, int role, int x0, int y0, int nx, int ny, const uint8_t* images, int channels, int taps, float* out) const;
  bool Trusted(int pair, int x, int y, const float* q, const uint8_t* state, const float* trust, float* range) const;
  bool Textured(const float* patch) const;
  bool CutBoth(Place* P, float range, const uint8_t* images, int channels) const;
  bool SeenByBoth(int cam, int x, int y, int* x2, int* y2) const;
  bool Compare(const Place& p, Match* m) const;
  bool FitTurns(const std::deque<Match>& matches, const RowMap* map, Fit* out, std::vector<Row>* used) const;
  bool FitBoth(const std::vector<Row>& rows, const std::deque<Shared>& shared, const std::array<int, 4>& agree, Fit* out) const;
  static uint32_t Random(uint32_t* state);

  RigCalib rig_;
  Options opt_;
  std::array<direct_map::PairFrame, 4> frames_;
  std::array<std::vector<uint8_t>, 4> keep_;     // masks, a few pixels tighter
  RowMap map_;
  std::deque<Match> matches_;
  std::deque<Shared> shared_;
  std::vector<Place> places_, places3_;          // (places3_: two for every place seen by three cameras)
  size_t n_places_ = 0, n_places3_ = 0;
  std::array<int, 4> as_left_{}, as_right_{};    // the pair in which camera k is the left / the right one
  std::array<std::array<int, 2>, 4> strip_{};    // columns of pair as_left_[k] in which there are places that the pair as_right_[k] sees as well
  double time_ = 0;
  Counts counts_;
  Says says_ = Says::kNothing;
  int same_ = 0;                                 // so many verdicts in a row were the same ...
  bool same_alarm_ = false;                      // ... this one ...
  double same_since_ = 0;                        // ... since then
  uint32_t random_, random3_;
};

}  // namespace depth_estimation
