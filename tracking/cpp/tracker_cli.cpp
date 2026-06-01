#include "particle_tracking.hpp"

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using EventList = std::vector<Event>;

// Analysis window and event prefilter settings used in the manuscript.
constexpr std::int64_t kDurationUs = 10'000'000;
constexpr int kIsolationCellSizePx = 2;
constexpr std::int64_t kIsolationCellSizeUs = 500;
constexpr int kIsoRadiusPx = 2;
constexpr std::int64_t kIsoWindowUs = 1000;
constexpr int kIsoMinNeighbors = 1;

// Particle-tracking parameters.
constexpr double kSigmaX = 2.0;
constexpr double kSigmaT = 10000.0;
constexpr int kMinEventsPerTrack = 8;
constexpr std::int64_t kRecentUs = 1000;
constexpr std::int64_t kRetireUs = 10000;

// CSV input parsing
struct CsvEventRow {
  int x = 0;
  int y = 0;
  int pol = 1;
  std::int64_t t = 0;
};

static bool parse_event_csv_row(const std::string &line, CsvEventRow &row) {
  std::stringstream ss(line);
  std::string x;
  std::string y;
  std::string pol;
  std::string t;

  if (!std::getline(ss, x, ','))
    return false;
  if (!std::getline(ss, y, ','))
    return false;
  if (!std::getline(ss, pol, ','))
    return false;
  if (!std::getline(ss, t, ','))
    return false;

  try {
    row.x = std::stoi(x);
    row.y = std::stoi(y);
    row.pol = std::stoi(pol);
    row.t = std::stoll(t);
  } catch (...) {
    return false;
  }

  return true;
}

// output as ndjson
static void write_track_ndjson(std::ostream &out, const ParticleResult &track) {
  out << "{";
  out << "\"particle_id\":" << track.particle_id << ",";
  out << "\"events\":[";
  for (std::size_t i = 0; i < track.events.size(); ++i) {
    const auto &ev = track.events[i];
    out << "[" << ev.x << "," << ev.y << "," << ev.t << "]";
    if (i + 1 < track.events.size())
      out << ",";
  }
  out << "]}";
  out << "\n";
}

// remove isolated events
struct SpaceTimeCell {
  int x_bin;
  int y_bin;
  std::int64_t t_bin;
  bool operator==(const SpaceTimeCell &o) const noexcept {
    return x_bin == o.x_bin && y_bin == o.y_bin && t_bin == o.t_bin;
  }
};

struct SpaceTimeCellHash {
  std::size_t operator()(const SpaceTimeCell &cell) const noexcept {
    std::size_t h = 1469598103934665603ull;
    auto mix = [&](std::size_t v) {
      h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    };
    mix(static_cast<std::size_t>(static_cast<std::uint32_t>(cell.x_bin)));
    mix(static_cast<std::size_t>(static_cast<std::uint32_t>(cell.y_bin)));
    mix(static_cast<std::size_t>(static_cast<std::uint64_t>(cell.t_bin)));
    return h;
  }
};

using SpaceTimeGrid =
    std::unordered_map<SpaceTimeCell, std::vector<std::size_t>,
                       SpaceTimeCellHash>;

static EventList keep_events_with_neighbors(const EventList &events) {
  if (events.empty())
    return {};

  const int neighbor_radius2 = kIsoRadiusPx * kIsoRadiusPx;
  const int x_cell_radius =
      (kIsoRadiusPx + kIsolationCellSizePx - 1) / kIsolationCellSizePx;
  const int y_cell_radius = x_cell_radius;
  const std::int64_t t_cell_radius =
      (kIsoWindowUs + kIsolationCellSizeUs - 1) / kIsolationCellSizeUs;

  SpaceTimeGrid grid;

  auto to_cell = [&](int x, int y, std::int64_t t_us) -> SpaceTimeCell {
    const int x_bin = x / kIsolationCellSizePx;
    const int y_bin = y / kIsolationCellSizePx;
    const std::int64_t t_bin = t_us / kIsolationCellSizeUs;
    return SpaceTimeCell{x_bin, y_bin, t_bin};
  };

  for (std::size_t i = 0; i < events.size(); ++i) {
    const int x = events[i].x;
    const int y = events[i].y;
    const std::int64_t t = events[i].t;
    grid[to_cell(x, y, t)].push_back(i);
  }

  auto has_min_neighbors = [&](std::size_t i) -> bool {
    const int x0 = events[i].x;
    const int y0 = events[i].y;
    const std::int64_t t0 = events[i].t;

    const SpaceTimeCell center_cell = to_cell(x0, y0, t0);

    int neighbor_count = 0;
    for (std::int64_t dt_bin = -t_cell_radius; dt_bin <= t_cell_radius;
         ++dt_bin) {
      for (int dy_bin = -y_cell_radius; dy_bin <= y_cell_radius; ++dy_bin) {
        for (int dx_bin = -x_cell_radius; dx_bin <= x_cell_radius; ++dx_bin) {
          const SpaceTimeCell neighbor_cell{center_cell.x_bin + dx_bin,
                                           center_cell.y_bin + dy_bin,
                                           center_cell.t_bin + dt_bin};
          auto it = grid.find(neighbor_cell);
          if (it == grid.end())
            continue;
          const auto &idxs = it->second;

          for (std::size_t j : idxs) {
            if (j == i)
              continue;
            const int x1 = events[j].x;
            const int y1 = events[j].y;
            const std::int64_t t1 = events[j].t;

            const int dx = x1 - x0;
            const int dy = y1 - y0;
            const std::int64_t dt = (t1 >= t0) ? (t1 - t0) : (t0 - t1);
            if (dx * dx + dy * dy <= neighbor_radius2 &&
                dt <= kIsoWindowUs) {
              ++neighbor_count;
              if (neighbor_count >= kIsoMinNeighbors)
                return true;
            }
          }
        }
      }
    }

    return false;
  };

  EventList kept_events;
  for (std::size_t i = 0; i < events.size(); ++i) {
    if (has_min_neighbors(i))
      kept_events.push_back(events[i]);
  }

  return kept_events;
}

static void remove_isolated_events(EventList &events) {
  const std::size_t before_n = events.size();
  std::cerr << "Prefilter (isolated-event removal): enabled\n";
  std::cerr << "  cell_px=" << kIsolationCellSizePx
            << " cell_us=" << kIsolationCellSizeUs
            << " r_px=" << kIsoRadiusPx
            << " w_us=" << kIsoWindowUs
            << " k=" << kIsoMinNeighbors << "\n";

  auto filtered = keep_events_with_neighbors(events);
  const std::size_t after_n = filtered.size();
  std::cerr << "  events: " << before_n << " -> " << after_n << " (kept "
            << (before_n ? (100.0 * double(after_n) / double(before_n)) : 0.0)
            << "%)\n";
  events.swap(filtered);
}

// event selection
static EventList read_windowed_events(std::ifstream &fin) {
  std::string line;

  EventList events;

  bool has_t0 = false;
  std::int64_t win_end = 0;

  while (std::getline(fin, line)) {
    CsvEventRow row;
    if (!parse_event_csv_row(line, row))
      continue;
    // Use positive-polarity events.
    if (row.pol != 1)
      continue;

    if (!has_t0) {
      has_t0 = true;
      win_end = row.t + kDurationUs;
    }

    if (row.t >= win_end)
      break;

    events.push_back(Event{row.x, row.y, row.t});
  }

  std::cerr << "Processed events (windowed): " << events.size() << "\n";

  return events;
}

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cerr << "ERROR: expected input.csv and output.ndjson.\n";
    return 1;
  }
  const std::string in_path = argv[1];
  const std::string out_path = argv[2];

  std::ifstream fin(in_path);
  if (!fin) {
    std::cerr << "ERROR: cannot open input: " << in_path << "\n";
    return 2;
  }
  std::ofstream fout(out_path);
  if (!fout) {
    std::cerr << "ERROR: cannot open output: " << out_path << "\n";
    return 3;
  }
  auto events = read_windowed_events(fin);
  if (events.empty()) {
    std::cerr << "No events after filtering/windowing.\n";
    return 0;
  }

  remove_isolated_events(events);
  if (events.empty()) {
    std::cerr << "No events after isolated-event prefilter.\n";
    return 0;
  }

  const auto tracks =
      track_particles(events, kSigmaX, kSigmaT, kMinEventsPerTrack,
                      kRecentUs, kRetireUs);

  for (const auto &track : tracks) {
    write_track_ndjson(fout, track);
  }

  std::cerr << "Tracks: " << tracks.size() << "\n";

  return 0;
}
