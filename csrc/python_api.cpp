#include <pybind11/pybind11.h>
#include <torch/python.h>

#ifdef HND_ENABLE_GIN
#include "hnd/engine.hpp"
#endif

#ifdef HND_ENABLE_IB
#include "hnd_ib/ib_engine.hpp"
#endif

#ifndef TORCH_EXTENSION_NAME
#define TORCH_EXTENSION_NAME _C
#endif

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "HND: host DDR -> NIC -> device HBM discrete small-message gather";

    // Two independent backends:
    //   gin - NCCL GPU-Initiated Networking; needs a communicator whose peers really use the
    //         network, so it cannot work on a single GPU with no peer.
    //   ib  - self-managed ibverbs loopback QP; works with one GPU and no peer at all.
#ifdef HND_ENABLE_GIN
    m.attr("HAS_GIN") = true;
    hnd::register_apis(m);
#else
    m.attr("HAS_GIN") = false;
#endif

#ifdef HND_ENABLE_IB
    m.attr("HAS_IB") = true;
    hnd::ib::register_ib_apis(m);
#else
    m.attr("HAS_IB") = false;
#endif
}
