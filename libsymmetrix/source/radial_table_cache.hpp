#pragma once

#include <algorithm>
#include <cstddef>
#include <list>
#include <memory>
#include <utility>

#include "nlohmann/json.hpp"

// A model-local LRU of immutable tables. A caller preparing a larger table
// may hold a reference after eviction, so the limit bounds retained entries
// independently of the temporary storage required by that preparation.
template <typename Key, typename Value>
class RadialTableCache {
public:
    using Handle = std::shared_ptr<const Value>;

    RadialTableCache(std::size_t max_bytes, std::size_t max_entries)
        : max_bytes_(max_bytes), max_entries_(max_entries) {}

    Handle find(const Key& key)
    {
        const auto entry = std::find_if(entries_.begin(), entries_.end(),
            [&key](const Entry& item) { return key == item.key; });
        if (entry == entries_.end()) {
            ++misses_;
            return {};
        }
        ++hits_;
        entries_.splice(entries_.begin(), entries_, entry);
        return entries_.front().value;
    }

    Handle insert(Key key, Value value, std::size_t bytes)
    {
        auto handle = std::make_shared<const Value>(std::move(value));
        if (!max_entries_ || !max_bytes_ || bytes > max_bytes_)
            return handle;
        const auto old = std::find_if(entries_.begin(), entries_.end(),
            [&key](const Entry& item) { return key == item.key; });
        if (old != entries_.end()) {
            bytes_ -= old->bytes;
            entries_.erase(old);
        }
        while (entries_.size() >= max_entries_ || bytes > max_bytes_-bytes_)
            evict_one();
        entries_.push_front({std::move(key), handle, bytes});
        bytes_ += bytes;
        return handle;
    }

    void set_limits(std::size_t max_bytes, std::size_t max_entries)
    {
        max_bytes_ = max_bytes;
        max_entries_ = max_entries;
        while (entries_.size() > max_entries_ || bytes_ > max_bytes_
            || (!max_bytes_ && !entries_.empty()))
            evict_one();
    }

    nlohmann::json report() const
    {
        return {
            {"hits", hits_}, {"misses", misses_}, {"evictions", evictions_},
            {"entries", entries_.size()}, {"bytes", bytes_},
            {"max_entries", max_entries_}, {"max_bytes", max_bytes_},
        };
    }

private:
    struct Entry {
        Key key;
        Handle value;
        std::size_t bytes;
    };

    void evict_one()
    {
        bytes_ -= entries_.back().bytes;
        entries_.pop_back();
        ++evictions_;
    }

    std::list<Entry> entries_;
    std::size_t max_bytes_;
    std::size_t max_entries_;
    std::size_t bytes_ = 0;
    std::size_t hits_ = 0;
    std::size_t misses_ = 0;
    std::size_t evictions_ = 0;
};
