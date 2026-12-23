# node SphAttnFull: the network's transformer, the attention blocks of the pyramid's last level and the gated fusions
list(APPEND OPS_SOURCES attention/attention_api.cpp attention/attention_plugin.cpp)
foreach(unit 1 2 3 4 5 6)
  list(APPEND OPS_SOURCES attention/unit${unit}.cu)
  # these kernels were written for (and checked with) the fast forms of division, square root and exponential; no NaN / Inf test depends on them
  set_source_files_properties(attention/unit${unit}.cu PROPERTIES COMPILE_OPTIONS "--use_fast_math")
endforeach()
