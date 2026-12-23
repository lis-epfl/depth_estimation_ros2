// Version of the kernels in this folder. TensorRT stores it with every custom node of an engine, and the graphs carry the same text (attribute
// plugin_version of their nodes): an engine loads only with the library it was built with. This matters because the weights reach the
// attention kernels as one prepared byte stream; with another order of the weights an engine would run and give wrong depth.
// CHANGE THE TEXT with every change of the kernels, their attributes or the weight stream, here and in the graphs, and rebuild the engines.
#pragma once
#define DEPTH_OPS_VERSION "r37-090d4af5"
