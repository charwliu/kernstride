#pragma once
#include <charconv>
#include <list>
#include "native.hpp"

namespace ks {
using AdmissionClock = std::chrono::steady_clock;

inline void check_media_deadline(AdmissionClock::time_point end) {
    if (AdmissionClock::now() >= end) {
        throw Error("media service timeout", 504, "service_timeout");
    }
}

// A replay can exhaust either its own queue budget or the original service budget.
struct AdmissionDeadline {
    AdmissionClock::time_point queue, service;
    auto expiry() const {
        return std::min(queue, service);
    }
    void check_at(AdmissionClock::time_point now) const {
        if (now < expiry()) {
            return;
        }
        if (service <= queue) {
            throw Error("service timeout", 504, "service_timeout");
        }
        throw Error("admission timeout", 429, "queue_timeout");
    }
};

inline std::chrono::milliseconds request_limit(std::string_view field, unsigned maximum, const char* key) {
    unsigned ms = 0;
    check(!field.empty(), key);
    auto [end, error] = std::from_chars(field.data(), field.data() + field.size(), ms);
    check(error == std::errc{} && end == field.data() + field.size() && ms && ms <= maximum, key);
    return std::chrono::milliseconds(ms);
}

// The runtime mutex protects all iterators. One turn per named session,
// FIFO within each session. Anonymous requests each have their own turn.
class AdmissionQueue {
    struct Entry {
        S model, session, label;
        AdmissionClock::time_point expiry;
        AdmissionClock::time_point retry{};
        unsigned bypasses = 0;
        bool reclaiming = false;
    };
    std::list<Entry> pending;
    S lastModel, lastSession, drainingLabel;

public:
    using Ticket = std::list<Entry>::iterator;
    // Named stops are serialized on the management thread. Preserve queued
    // requests and their deadlines while allowing unrelated groups to run.
    void drain(S label) {
        drainingLabel = std::move(label);
    }
    Ticket push(const S& model, const S& session, AdmissionClock::time_point expiry, S label = {}) {
        return pending.emplace(pending.end(), Entry{model, session, std::move(label), expiry});
    }
    size_t size() const {
        return pending.size();
    }
    // Only a failed reservation can yield a turn. After three intervening grants
    // retain priority until the reservation succeeds, is cancelled or expires.
    void pressure(Ticket ticket, AdmissionClock::time_point now) {
        ticket->retry = now + std::chrono::milliseconds(100);
    }
    // Unrelated notifications must not restart a reservation's 100 ms delay.
    AdmissionClock::time_point wake_at(Ticket ticket, AdmissionClock::time_point now) const {
        auto wake = std::min(ticket->expiry, now + std::chrono::milliseconds(100));
        return ticket->retry > now ? std::min(wake, ticket->retry) : wake;
    }
    bool backing_off(Ticket ticket, AdmissionClock::time_point now) const {
        return ticket->retry > now;
    }
    void released() {
        for (auto& entry : pending) {
            if (entry.retry != AdmissionClock::time_point{}) {
                entry.retry = AdmissionClock::time_point::min();
            }
        }
    }
    template <class Busy>
    bool eligible(Ticket ticket, AdmissionClock::time_point now, Busy busy) const {
        auto repeat = pending.end();
        auto first = pending.end();
        for (auto it = pending.begin(); it != pending.end(); ++it) {
            if (it->reclaiming || (!drainingLabel.empty() && it->label == drainingLabel) || it->expiry <= now ||
                busy(it->model, it->session)) {
                continue;
            }
            if (!it->session.empty() && std::any_of(pending.begin(), it, [&](const Entry& prior) {
                    return prior.expiry > now && prior.model == it->model && prior.session == it->session;
                })) {
                continue;
            }
            if (it->bypasses >= 3) {
                return it == ticket;
            }
            if (it->retry > now) {
                continue;
            }
            // Requests can arrive during a turn, after grant rotated the backlog.
            if (!it->session.empty() && it->model == lastModel && it->session == lastSession) {
                if (repeat == pending.end()) {
                    repeat = it;
                }
                continue;
            }
            if (first == pending.end()) {
                first = it;
            }
        }
        return (first == pending.end() ? repeat : first) == ticket;
    }
    void cancel(Ticket ticket) {
        pending.erase(ticket);
    }
    void grant(Ticket ticket) {
        for (auto& entry : pending) {
            if (entry.retry != AdmissionClock::time_point{} && entry.bypasses < 3) {
                ++entry.bypasses;
            }
        }
        if (!ticket->session.empty()) {
            std::list<Entry> later;
            for (auto it = std::next(ticket); it != pending.end();) {
                auto candidate = it++;
                if (candidate->model == ticket->model && candidate->session == ticket->session) {
                    later.splice(later.end(), pending, candidate);
                }
            }
            pending.splice(pending.end(), later);
        }
        lastModel = std::move(ticket->model);
        lastSession = std::move(ticket->session);
        pending.erase(ticket);
    }
};
} // namespace ks
