#include "depth_estimation_ros2/engine_ops.hpp"

#include <dlfcn.h>
#include <elf.h>
#include <limits.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <vector>

namespace depth_estimation {
namespace {

const char* const kFile = "libdepth_engine_ops.so";
std::mutex g_mutex;
std::string g_file, g_version;

std::string ProgramFolder() {
  char buf[PATH_MAX + 1];
  const ssize_t n = readlink("/proc/self/exe", buf, PATH_MAX);      // (follows the links of a build with --symlink-install)
  if (n <= 0) return ".";
  const std::string p(buf, static_cast<size_t>(n));
  const size_t s = p.rfind('/');
  return s == std::string::npos ? "." : p.substr(0, s);
}

// dlopen maps the file. If the end is missing (power lost or the disk full while it was built), the first access there ends the process with SIGBUS and
// without a word. So the size is compared with what the ELF header promises first. "" = whole (or no 64-bit ELF file: dlopen says so itself)
std::string CutOff(const std::string& file) {
  std::ifstream f(file, std::ios::binary | std::ios::ate);
  const uint64_t size = f ? static_cast<uint64_t>(f.tellg()) : 0;
  if (size == 0) return "it is empty";
  Elf64_Ehdr h;
  if (size >= sizeof h) {
    f.seekg(0);
    f.read(reinterpret_cast<char*>(&h), sizeof h);
    if (!f || std::memcmp(h.e_ident, ELFMAG, SELFMAG) != 0 || h.e_ident[EI_CLASS] != ELFCLASS64) return "";
    uint64_t end = std::max(h.e_shoff + static_cast<uint64_t>(h.e_shnum) * h.e_shentsize, h.e_phoff + static_cast<uint64_t>(h.e_phnum) * sizeof(Elf64_Phdr));
    if (size >= end && h.e_phentsize == sizeof(Elf64_Phdr)) {
      std::vector<Elf64_Phdr> p(h.e_phnum);
      f.seekg(static_cast<std::streamoff>(h.e_phoff));
      f.read(reinterpret_cast<char*>(p.data()), static_cast<std::streamsize>(p.size() * sizeof(Elf64_Phdr)));
      for (const Elf64_Phdr& s : p)
        if (s.p_type == PT_LOAD) end = std::max<uint64_t>(end, s.p_offset + s.p_filesz);
    }
    if (size >= end) return "";
    return "it is cut off: " + std::to_string(size) + " of at least " + std::to_string(end) + " bytes";
  }
  return "it is cut off: " + std::to_string(size) + " bytes";
}

}  // namespace

std::string LoadEngineOps(const std::string& path) {
  std::lock_guard<std::mutex> lock(g_mutex);
  if (!g_file.empty()) return "";
  const char* env = std::getenv("DEPTH_ENGINE_OPS");
  const std::string file = !path.empty() ? path : env && *env ? env : ProgramFolder() + "/" + kFile;
  if (access(file.c_str(), R_OK) != 0) return "the kernel library " + file + " is missing (it is built with the package: colcon build, CMake option BUILD_ENGINE_OPS)";
  const std::string cut = CutOff(file);
  if (!cut.empty()) return "the kernel library " + file + " is damaged (" + cut + "): rebuild the package on this machine";
  void* h = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);             // its static constructors register the plugins; never closed
  if (!h) {
    const char* e = dlerror();
    return "the kernel library " + file + " cannot be loaded (" + (e ? e : "unknown error") + "): rebuild the package on this machine";
  }
  using VersionFn = const char* (*)();
  const auto fn = reinterpret_cast<VersionFn>(dlsym(h, "depth_engine_ops_version"));
  if (!fn) return file + " is not the kernel library of this package (no version in it)";
  g_version = fn();
  g_file = file;
  return "";
}

std::string EngineOpsVersion() {
  std::lock_guard<std::mutex> lock(g_mutex);
  return g_version;
}

std::string EngineOpsFile() {
  std::lock_guard<std::mutex> lock(g_mutex);
  return g_file;
}

}  // namespace depth_estimation
