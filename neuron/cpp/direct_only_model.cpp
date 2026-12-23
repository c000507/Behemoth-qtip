// NeuronModel with only the Backend path (the direct-NEFF backend, direct_model.cpp), without libnrt and without the Llama graphs:
// host tests of direct_model.cpp + neuron_engine.cpp against the fake worker (tools/direct_worker.py --fake), host_test.sh.
#include "neuron_model.hpp"

namespace neuron {
struct NeuronModel::Impl {};
NeuronModel::NeuronModel(const ModelOptions &o) {
    if (!is_direct_requested())
        throw std::invalid_argument("direct_only_model: set BEHEMOTH_NEURON_DIRECT_CMD");
    backend_ = make_direct_backend(o);
}
NeuronModel::~NeuronModel() = default;
bool NeuronModel::recurrent() const { return true; }
int NeuronModel::cache_pages() const { return backend_->cache_pages(); }
int NeuronModel::vocab() const { return backend_->vocab(); }
int NeuronModel::max_decode_rows() const { return backend_->max_decode_rows(); }
int NeuronModel::decode_bucket_pages(int p) const { return backend_->decode_bucket_pages(p); }
bool NeuronModel::has_shared_verify() const { return false; }
const std::vector<int> &NeuronModel::eos() const { return backend_->eos(); }
int NeuronModel::max_context() const { return backend_->max_context(); }
std::span<const float> NeuronModel::forward(const behemoth::InferenceBatch &b, bool want_argmax) { return backend_->forward(b, want_argmax); }
bool NeuronModel::device_argmax_used() const { return false; }
int NeuronModel::device_token(size_t i) const { return backend_->device_token(i); }
bool NeuronModel::device_argmax_default() const { return backend_->device_argmax_default(); }
int NeuronModel::max_sequences() const { return backend_->max_sequences(); }
int NeuronModel::max_prefilling() const { return backend_->max_prefilling(); }
int NeuronModel::prefill_align() const { return backend_->prefill_align(); }
bool NeuronModel::recover(const std::string &why) { return backend_->recover(why); }
int NeuronModel::mtp_max_drafts() const { return 0; }
int NeuronModel::mtp_max_drafts(int, int) const { return 0; }
std::vector<int> NeuronModel::mtp_draft(std::span<const int>, int, std::span<const int>, int) { return {}; }
nlohmann::json NeuronModel::last_profile() const { return backend_->last_profile(); }
size_t NeuronModel::kv_page_bytes() const { return 0; }
void NeuronModel::kv_save(std::span<const int>, std::span<const int>, std::byte *) { throw std::logic_error("no K/V copies"); }
void NeuronModel::kv_restore(std::span<const int>, std::span<const int>, const std::byte *) { throw std::logic_error("no K/V copies"); }
size_t NeuronModel::state_bytes() const { return 0; }
void NeuronModel::state_save(int, std::byte *) { throw std::logic_error("no state snapshots"); }
void NeuronModel::state_restore(int, const std::byte *) { throw std::logic_error("no state snapshots"); }
void NeuronModel::state_drop(int first_page) { backend_->state_drop(first_page); }
bool NeuronModel::drop_finished_state() const { return backend_->drop_finished_state(); }
} // namespace neuron
