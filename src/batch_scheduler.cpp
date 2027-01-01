#include "batch_scheduler.h"
#include "chat_turn.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <future>
#include <list>
#include <thread>

namespace rdna4 {
namespace {

using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Job {
  uint64_t id;
  BatchRequest input;
  std::shared_ptr<RequestChannel> channel;
  Clock::time_point queued = Clock::now();
  Clock::time_point admission_started{}, round_started{}, first_token{}, last_token{};
  BatchMetrics metrics;
  ModelLease lease;
  std::unique_ptr<ChatTurn> turn;
  TurnDemand demand;
  SlotTicket ticket;
  bool wait_for_drain = false;

  Job(uint64_t id, BatchRequest input, std::shared_ptr<RequestChannel> channel)
      : id(id), input(std::move(input)), channel(std::move(channel)) {}

  ChatStream events() const {
    ChatStream stream;
    stream.queue_wait_ms = elapsed(queued);
    stream.disconnected = [ch = channel] { return ch->cancelled() || ch->failed(); };
    if (input.request.get_bool("stream")) {
      stream.defer_structured_content = bool(input.fallback);
      if (!input.images.empty() && input.request.get_bool("vision_progress"))
        stream.on_vision = [ch = channel](VisionProgress p) { return ch->push(p); };
      stream.on_delta = [ch = channel](const auto& delta) { return ch->push(delta); };
      stream.on_prefill = [ch = channel](int n, int total, int cached, int computed, double ms) {
        return ch->push(PrefillProgress{n, total, cached, computed, ms});
      };
    }
    return stream;
  }

  void prepare(const ModelLease& model) {
    auto& session = model.session();
    auto stream = events();
    auto prompt = prepare_prompt(session, input.model, input.request, input.images, stream.on_vision);
    turn = std::make_unique<ChatTurn>(session, std::move(prompt), input.request,
                                      input.model.context_length, input.limit, input.sampler, std::move(stream));
    demand = turn->demand();
    demand.exclusive |= input.model.eager_projector() || !input.images.empty();
  }

  void observe(GenRequest& req) {
    round_started = Clock::now();
    first_token = {};
    req.on_token = [this, publish = std::move(req.on_token)](int token) {
      const auto now = Clock::now();
      auto ms = [&](auto start) { return std::chrono::duration<double, std::milli>(now - start).count(); };
      if (first_token == Clock::time_point{}) {
        first_token = now;
        metrics.prefill_wall_ms += ms(round_started);
      }
      if (last_token == Clock::time_point{}) metrics.time_to_first_token_ms = ms(queued);
      else metrics.maximum_inter_token_gap_ms = std::max(metrics.maximum_inter_token_gap_ms, ms(last_token));
      last_token = now;
      return publish(token);
    };
  }

  void account(GenResult& gen) {
    metrics.prefill_gpu_ms += gen.prefill_ms;
    metrics.committed_rows += gen.out_ids.size();
    metrics.accepted_draft_rows += gen.spec_accepted;
    // Charge the lane for time spent waiting for the peer, too.
    if (first_token != Clock::time_point{}) gen.decode_ms = elapsed(first_token);
    metrics.decode_wall_ms += gen.decode_ms;
  }

  bool matches(SlotTicket t) const {
    return t.slot == ticket.slot && t.model_epoch == ticket.model_epoch &&
           t.incarnation == ticket.incarnation && t.request_id == ticket.request_id;
  }
};

using Queue = std::list<std::unique_ptr<Job>>;

// No references back into the scheduler from a channel that outlives it.
struct Inbox {
  std::mutex mu;
  std::condition_variable cv;
  bool signalled = false, stopping = false;
  uint64_t sequence = 0;
  Queue incoming;
  std::vector<std::weak_ptr<RequestChannel>> live;

  void wake() {
    std::lock_guard lock(mu);
    signalled = true;
    cv.notify_one();
  }
};

} // namespace

struct BatchScheduler::Impl {
  ServerCallbacks cb;
  std::shared_ptr<Inbox> inbox = std::make_shared<Inbox>();
  std::thread owner;

  // The following state belongs exclusively to owner.
  Queue queue;
  std::array<std::unique_ptr<Job>, 2> slots;
  std::exception_ptr release_failure;
  uint64_t scoped_epoch = 0;

  explicit Impl(ServerCallbacks callbacks) : cb(std::move(callbacks)) {
    std::promise<void> initialized;
    auto ready = initialized.get_future();
    owner = std::thread([this, init = std::move(initialized)]() mutable {
      try {
        if (!cb.preload_model.empty()) {
          std::string error;
          if (!cb.with_model(cb.preload_model, [](ModelSession&) {}, error))
            throw std::runtime_error(error);
        }
        init.set_value();
      } catch (...) {
        init.set_exception(std::current_exception());
        return;
      }
      run();
      // Even a prepared, memory-blocked queue head can own session data.
      queue.clear();
      if (cb.unload_model) cb.unload_model();
    });
    try { ready.get(); }
    catch (...) { owner.join(); throw; }
  }

  ~Impl() {
    stop();
    owner.join();
  }

  void stop() {
    std::vector<std::weak_ptr<RequestChannel>> live;
    {
      std::lock_guard lock(inbox->mu);
      inbox->stopping = true;
      live.swap(inbox->live);
    }
    inbox->cv.notify_one();
    for (auto& weak : live)
      if (auto ch = weak.lock()) ch->cancel();
  }

  std::shared_ptr<RequestChannel> submit(BatchRequest input) {
    auto ch = std::make_shared<RequestChannel>([weak = std::weak_ptr(inbox)] {
      if (auto in = weak.lock()) in->wake();
    });
    std::unique_lock lock(inbox->mu);
    if (inbox->stopping) {
      lock.unlock();
      ch->cancel();
      return ch;
    }
    std::erase_if(inbox->live, [](auto& weak) { return weak.expired(); });
    // A speculative prefill must never queue behind a user request or switch models.
    if (input.limit == kPrefillOnly && (!inbox->live.empty() || cb.active_model() != input.model.id))
      throw std::invalid_argument("Engine unavailable for prefill");
    inbox->live.push_back(ch);
    inbox->incoming.push_back(std::make_unique<Job>(++inbox->sequence, std::move(input), ch));
    lock.unlock();
    inbox->cv.notify_one();
    return ch;
  }

  // Consume notifications before examining channels. A wake during step(),
  // admission, or the subsequent scan remains latched until the next scan.
  bool collect(bool wait) {
    std::unique_lock lock(inbox->mu);
    if (wait) inbox->cv.wait(lock, [&] {
      return inbox->stopping || inbox->signalled || !inbox->incoming.empty();
    });
    if (inbox->stopping) return false;
    inbox->signalled = false;
    queue.splice(queue.end(), inbox->incoming);
    lock.unlock();
    queue.remove_if([](const auto& job) { return job->channel->cancelled(); });
    return true;
  }

  bool busy() const { return slots[0] || slots[1]; }

  void retire(BatchBackend& backend, size_t slot, bool cancel,
              ChatResult result = {}, std::exception_ptr failure = {}) {
    auto job = std::move(slots[slot]);
    if (cancel) backend.cancel(job->ticket);
    try { backend.release(job->ticket); }
    catch (...) { release_failure = failure = std::current_exception(); }
    job->channel->finish(std::move(result), failure, job->metrics);
  }

  void start(BatchBackend& backend, size_t slot) {
    auto& job = *slots[slot];
    try {
      auto request = job.turn->begin_round();
      if (request && !job.channel->cancelled()) {
        job.observe(*request);
        backend.start_round(job.ticket, std::move(*request));
        return;
      }
      retire(backend, slot, true);
    } catch (...) {
      retire(backend, slot, true, {}, std::current_exception());
    }
  }

  void complete(BatchBackend& backend, RoundCompletion completion) {
    const auto i = completion.ticket.slot;
    if (i >= slots.size() || !slots[i] || !slots[i]->matches(completion.ticket)) return;
    auto& job = *slots[i];
    if (job.channel->cancelled() || job.channel->failed()) return retire(backend, i, true);
    try {
      if (completion.failure) std::rethrow_exception(completion.failure);
      job.account(completion.result);
      if (job.turn->complete_round(std::move(completion.result))) return start(backend, i);
      retire(backend, i, false, job.turn->finish());
    } catch (...) {
      // A formatter/validation error after a completed round cannot make
      // the already committed KV unsafe. Only cancel a failed backend.
      retire(backend, i, bool(completion.failure), {}, std::current_exception());
    }
  }

  // Only the FIFO head may attempt admission. Wait and RequiresSolo both
  // prevent smaller jobs from repeatedly backfilling ahead of that head.
  bool admit(const ModelLease& model, BatchBackend& backend) {
    auto& job = *queue.front();
    if (busy() && (job.wait_for_drain || job.input.model.eager_projector() ||
                   !job.input.images.empty() || model.session().has_projector())) return false;
    try {
      if (!job.turn) {
        job.admission_started = Clock::now();
        job.metrics.queued_ms = elapsed(job.queued);
        job.prepare(model);
      }
      if (job.channel->cancelled()) {
        queue.pop_front();
        return true;
      }
      auto admission = backend.admit(job.id, job.demand);
      if (admission.status == AdmitStatus::RequiresSolo) {
        job.demand.exclusive = true;
        if (!busy()) admission = backend.admit(job.id, job.demand);
      }
      if (admission.status == AdmitStatus::Wait ||
          (admission.status == AdmitStatus::RequiresSolo && busy())) {
        job.wait_for_drain = busy();
        return false;
      }
      if (admission.status != AdmitStatus::Granted)
        throw std::runtime_error(admission.error.empty() ? "Batch admission rejected" : admission.error);
      const auto slot = admission.ticket.slot;
      if (slot >= slots.size() || slots[slot] || admission.ticket.request_id != job.id) {
        backend.cancel(admission.ticket);
        backend.release(admission.ticket);
        throw std::runtime_error("Invalid batch admission ticket");
      }
      job.ticket = admission.ticket;
      job.lease = model.for_request(job.id);
      job.metrics.model_epoch = job.lease.epoch();
      job.metrics.request_id = job.lease.request_id();
      job.metrics.admission_ms = elapsed(job.admission_started);
      job.channel->admit();
      slots[slot] = std::move(queue.front());
      queue.pop_front();
      start(backend, slot);
    } catch (...) {
      job.channel->finish({}, std::current_exception());
      queue.pop_front();
    }
    return true;
  }

  void drive(const ModelLease& model, const std::string& id, BatchBackend& backend) {
    release_failure = {};
    bool wait = false;
    while (collect(wait)) {
      for (size_t i = 0; i < slots.size(); ++i)
        if (slots[i] && (slots[i]->channel->cancelled() || slots[i]->channel->failed()))
          retire(backend, i, true);

      // A failed release may leave a backend ticket live. Fence before
      // admitting another job or sleeping with that session pinned.
      while (!release_failure && !queue.empty() && queue.front()->input.model.id == id &&
             (!slots[0] || !slots[1]) &&
             !(slots[0] && slots[0]->demand.exclusive) && !(slots[1] && slots[1]->demand.exclusive)) {
        if (!admit(model, backend)) break;
      }
      if (release_failure) std::rethrow_exception(release_failure);
      if (!busy()) {
        if (!queue.empty() && queue.front()->input.model.id != id) return;
        // An idle lease can sleep in collect(true) with the primary KV hot.
        // Return a scoped with_model callback so the embedder can unlock.
        if (queue.empty() && !cb.lease_model) return;
        wait = true;
        continue;
      }

      uint8_t mask = 0;
      for (size_t i = 0; i < slots.size(); ++i)
        if (slots[i] && slots[i]->channel->writable()) mask |= uint8_t(1u << i);
      wait = !mask;
      if (mask) {
        auto step = backend.step(mask);
        wait = step.kind == StepKind::Waiting && !step.advanced_mask && step.completed.empty();
        for (size_t i = 0; i < slots.size(); ++i) {
          if (!slots[i] || !(step.advanced_mask & (1u << i))) continue;
          auto& metrics = slots[i]->metrics;
          if (step.kind == StepKind::PairedVerify) ++metrics.paired_rounds;
          if (step.kind == StepKind::Decode) {
            ++metrics.solo_rounds;
            ++metrics.decode_steps;
          }
        }
        for (auto& completion : step.completed) complete(backend, std::move(completion));
      }
    }
    for (size_t i = 0; i < slots.size(); ++i)
      if (slots[i]) retire(backend, i, true);
  }

  void serve_model(const ModelLease& model, const std::string& id) {
    auto& session = model.session();
    auto* backend = session.batch_backend();
    if (!backend) {
      auto job = std::move(queue.front());
      queue.pop_front();
      if (job->channel->cancelled()) return;
      job->channel->admit();
      auto& input = job->input;
      try {
        auto generate = [&](const ChatStream& stream) {
          auto prompt = prepare_prompt(session, input.model, input.request, input.images, stream.on_vision);
          return generate_chat(session, std::move(prompt), input.request, input.model.context_length,
                               input.limit, input.sampler, stream);
        };
        if (auto& transport = input.fallback) {
          // No peer can be active here. Keep the original direct callbacks,
          // without queueing, copying or locking on each generated token.
          std::lock_guard lock(transport->mutex);
          if (transport->stream && !job->channel->cancelled())
            job->channel->finish(generate(*transport->stream));
        } else {
          job->channel->finish(generate(job->events()));
        }
      } catch (...) { job->channel->finish({}, std::current_exception()); }
      return;
    }
    session.set_batch_wakeup([weak = std::weak_ptr(inbox)] {
      if (auto in = weak.lock()) in->wake();
    });
    try { drive(model, id, *backend); }
    catch (...) {
      auto failure = std::current_exception();
      for (size_t i = 0; i < slots.size(); ++i)
        if (slots[i]) retire(*backend, i, true, {}, failure);
      // An embedder may provide a different session on the next with_model.
      if (!queue.empty()) queue.front()->turn.reset();
    }
    try {
      session.set_batch_wakeup({});
      backend->drain();
    } catch (...) {
      // Never admit another model after an unsuccessful fence.
      std::fputs("[BATCH] Backend drain failed, stopping admission\n", stderr);
      stop();
    }
  }

  void run() {
    while (collect(queue.empty())) {
      if (queue.empty()) continue;
      const auto id = queue.front()->input.model.id;
      const auto request = queue.front()->id;
      if (queue.front()->channel->cancelled()) continue;
      try {
        std::string error;
        if (cb.lease_model) {
          auto model = cb.lease_model(id, error);
          if (!model) throw std::runtime_error(error);
          serve_model(model, id);
        } else {
          // Legacy embedders pin the model for the dynamic extent of use().
          // All tickets retire and drain before this callback returns.
          if (!cb.with_model(id, [&](ModelSession& session) {
                ModelLease borrowed({&session, [](ModelSession*) {}}, ++scoped_epoch);
                serve_model(borrowed, id);
              }, error)) throw std::runtime_error(error);
        }
      } catch (...) {
        if (!queue.empty() && queue.front()->id == request) {
          queue.front()->channel->finish({}, std::current_exception());
          queue.pop_front();
        }
      }
    }
  }
};

BatchScheduler::BatchScheduler(ServerCallbacks callbacks) : impl_(std::make_unique<Impl>(std::move(callbacks))) {}
BatchScheduler::~BatchScheduler() = default;
std::shared_ptr<RequestChannel> BatchScheduler::submit(BatchRequest input) {
  return impl_->submit(std::move(input));
}
void BatchScheduler::stop() { impl_->stop(); }
void BatchScheduler::notify_ready() { impl_->inbox->wake(); }

} // namespace rdna4
