#include "tracing.hh"
#include "context.hh"
#include "log.hh"
#include "json.hpp"
#include "misc.hh"

namespace tr
{

enum trace_format
{
    TAURAY,
    TRACE_EVENT_FORMAT
};

tracing_record::tracing_record(context* ctx)
: ctx(ctx), frame_counter(0), host_finished_frame_counter(0), device_finished_frame_counter(0)
{
}

void tracing_record::init(unsigned max_timestamps)
{
    this->max_timestamps = max_timestamps;
    if(max_timestamps)
    {
        auto& devices = ctx->get_devices();
        timing_resources.resize(devices.size());
        for(size_t i = 0; i < devices.size(); ++i)
        {
            timing_data& t = timing_resources[i];
            t.timestamp_pools.resize(MAX_FRAMES_IN_FLIGHT);
            vk::CommandBuffer cb = begin_command_buffer(devices[i]);
            for(size_t j = 0; j < MAX_FRAMES_IN_FLIGHT; ++j)
            {
                t.timestamp_pools[j] = vkm(
                    devices[i],
                    devices[i].logical.createQueryPool({
                        {}, vk::QueryType::eTimestamp, max_timestamps * 2u
                    })
                );
                cb.resetQueryPool(t.timestamp_pools[j], 0, max_timestamps*2u);
            }
            end_command_buffer(devices[i], cb);

            for(unsigned j = 0; j < max_timestamps; ++j)
                t.available_queries.insert(j);
            t.last_results.resize(MAX_FRAMES_IN_FLIGHT);
            for(std::vector<uint64_t>& frame_results: t.last_results)
                frame_results.resize(max_timestamps*2, 0);
            // Each e64 query result is followed by one uint64 availability
            // value. Keep this per-device scratch allocation out of the
            // per-frame timing path.
            t.query_results.resize(max_timestamps*4, 0);

            // A timestamp query only guarantees the low timestampValidBits
            // bits. Timers can be recorded on the graphics, compute, or
            // transfer queues created by this device, so use the common
            // subset of those queue families. Unused families (for example,
            // video queues) must not reduce the mask: their counters are
            // unrelated to any command buffer timed here.
            const std::vector<vk::QueueFamilyProperties> queue_families =
                devices[i].physical.getQueueFamilyProperties();
            const uint32_t used_queue_families[] = {
                devices[i].graphics_family_index,
                devices[i].compute_family_index,
                devices[i].transfer_family_index
            };
            uint32_t valid_bits = 64;
            for(uint32_t family_index: used_queue_families)
            {
                valid_bits = std::min(
                    valid_bits,
                    queue_families[family_index].timestampValidBits
                );
            }
            // Absolute trace ordering and trace-event output need a counter
            // that cannot wrap during the process lifetime. A modular
            // subtraction is sufficient for an individual duration, but not
            // for sorting events or placing them on a cross-frame timeline.
            // Disable GPU traces on narrower counters instead of emitting
            // plausible-looking but incorrect frame spans.
            if(valid_bits < 64)
            {
                t.timestamp_mask = 0;
                TR_WARN(
                    "GPU tracing disabled for device ",
                    devices[i].props.deviceName,
                    ": selected queues expose only ", valid_bits,
                    " timestamp bits (64 required)."
                );
            }
        }

        host_reference_ns = std::chrono::duration_cast<std::chrono::duration<double>>(std::chrono::steady_clock::now().time_since_epoch()).count() * 1e9;
        for(size_t i = 0; i < devices.size(); ++i)
        {
           vk::CalibratedTimestampInfoEXT info;
           info.timeDomain = vk::TimeDomainEXT::eDevice;
           timing_resources[i].device_reference_timestamp =
               devices[i].logical.getCalibratedTimestampEXT(info).first &
               timing_resources[i].timestamp_mask;
        }
    }
}

void tracing_record::deinit()
{
    timing_resources.clear();
}

void tracing_record::begin_frame()
{
    finish_host_frame();

    if(times.size() != 0 && times.front().frame_number + 1 < device_finished_frame_counter)
        times.pop_front();

    times.push_back({frame_counter, {}, {}});
    frame_counter++;
}

void tracing_record::host_wait()
{
    if(times.size() == 0) return;
    wait_start_time = std::chrono::steady_clock::now();
    timing_result& res = times.back();
    res.host_traces.push_back({
        std::chrono::duration_cast<std::chrono::duration<double>>(frame_start_time.time_since_epoch()).count() * 1e9 - host_reference_ns,
        std::chrono::duration_cast<std::chrono::duration<double>>(wait_start_time - frame_start_time).count() * 1e9,
        "CPU working"
    });
}

void tracing_record::device_finish_frame()
{
    if(max_timestamps == 0) return;

    timing_result* res = nullptr;
    for(auto it = times.begin(); it != times.end(); ++it)
    {
        if(it->frame_number == device_finished_frame_counter)
            res = &*it;
    }
    if(!res) return;

    uint32_t findex = res->frame_number%MAX_FRAMES_IN_FLIGHT;

    const auto& devices = ctx->get_devices();
    res->device_traces.resize(devices.size());
    for(size_t i = 0; i < res->device_traces.size(); ++i)
    {
        timing_data& t = timing_resources[i];
        std::vector<uint64_t>& last_results = t.last_results[findex];
        const uint32_t query_count = max_timestamps * 2u;
        // eWithAvailability appends one uint64 availability value to each e64
        // query result. This prevents a completed begin paired with an
        // incomplete end from being interpreted as a wrapped duration.
        std::fill(t.query_results.begin(), t.query_results.end(), uint64_t(0));
        std::vector<uint64_t>& results = t.query_results;
        (void)devices[i].logical.getQueryPoolResults(
            t.timestamp_pools[findex],
            0,
            query_count,
            results.size()*sizeof(uint64_t),
            results.data(),
            2u*sizeof(uint64_t),
            vk::QueryResultFlagBits::e64 |
                vk::QueryResultFlagBits::eWithAvailability
        );
        for(const auto& pair: t.reserved_queries)
        {
            const size_t begin_query = pair.first * 2u;
            const size_t end_query = begin_query + 1u;
            const size_t begin_result = begin_query * 2u;
            const size_t end_result = end_query * 2u;

            // Without this gate, a completed begin paired with an unavailable
            // (zero-filled) end underflows uint64_t and produces durations on
            // the order of 2^64 timestamp ticks.
            if(results[begin_result + 1u] == 0 ||
               results[end_result + 1u] == 0 ||
               t.timestamp_mask == 0)
            {
                continue;
            }

            uint64_t begin = results[begin_result] & t.timestamp_mask;
            uint64_t end = results[end_result] & t.timestamp_mask;

            // If the timing didn't change, the timer isn't being actively
            // updated and therefore its section is not running. So, we skip it
            // in order to avoid getting weird results.
            if(
                begin != last_results[begin_query] ||
                end != last_results[end_query]
            ){
                res->device_traces[i].push_back(trace_event{
                    double((begin - t.device_reference_timestamp) &
                           t.timestamp_mask)*
                        double(devices[i].props.limits.timestampPeriod),
                    double((end - begin) & t.timestamp_mask) *
                        double(devices[i].props.limits.timestampPeriod),
                    pair.second
                });
            }

            last_results[begin_query] = begin;
            last_results[end_query] = end;
        }
        std::sort(
            res->device_traces[i].begin(),
            res->device_traces[i].end(),
            [](const trace_event& a, const trace_event& b){
                return a.start_ns < b.start_ns;
            }
        );
    }

    device_finished_frame_counter++;
}

void tracing_record::wait_all_frames(bool print_traces, trace_format format)
{
    if(max_timestamps == 0) return;
    host_wait();
    ctx->sync();
    finish_host_frame();
    while(device_finished_frame_counter < frame_counter)
    {
        device_finish_frame();
        if(print_traces)
            print_last_trace(format);
    }
}

int tracing_record::register_timer(size_t device_index, const std::string& name)
{
    if(max_timestamps == 0) return -1;
    timing_data& t = timing_resources[device_index];
    if(t.timestamp_mask == 0) return -1;
    if(t.available_queries.size() == 0)
        throw std::runtime_error(
            "Not enough timer queries in pool! Increase max_timestamps!"
        );
    auto it = t.available_queries.begin();
    int ret = *it;
    t.reserved_queries[ret] = name;
    t.available_queries.erase(it);
    return ret;
}

void tracing_record::unregister_timer(size_t device_index, int timer_id)
{
    if(max_timestamps == 0 || timer_id < 0) return;
    timing_data& t = timing_resources[device_index];
    t.reserved_queries.erase(timer_id);
    t.available_queries.insert(timer_id);
}

vk::QueryPool tracing_record::get_timestamp_pool(size_t device_index, uint32_t frame_index)
{
    if(max_timestamps == 0) return {};
    return timing_resources[device_index].timestamp_pools[frame_index];
}

float tracing_record::get_duration(size_t device_index, const std::string& name) const
{
    const timing_result* res = find_latest_finished_frame();
    if(!res) return 0.0f;
    float total_time = 0.0f;
    for(const trace_event& ti: res->device_traces[device_index])
    {
        if(ti.name.compare(0, name.length(), name) == 0)
            total_time += ti.duration_ns;
    }
    return total_time;
}

std::optional<double> tracing_record::get_exact_duration_ns(
    size_t device_index,
    uint32_t frame_number,
    const std::string& name
) const {
    for(const timing_result& result: times)
    {
        if(result.frame_number != frame_number ||
           device_index >= result.device_traces.size())
        {
            continue;
        }

        double duration = 0.0;
        bool found = false;
        for(const trace_event& event: result.device_traces[device_index])
        {
            if(event.name == name)
            {
                duration += event.duration_ns;
                found = true;
            }
        }
        if(found)
            return duration;
        return std::nullopt;
    }
    return std::nullopt;
}

void tracing_record::print_last_trace(trace_format format)
{
    const timing_result* res = find_latest_finished_frame();
    if(!res) return;

    switch(format)
    {
    default:
    case SIMPLE:
        print_simple_trace(*res);
        break;
    case TRACE_EVENT_FORMAT:
        print_tef_trace(*res);
        break;
    }
}

void tracing_record::finish_host_frame()
{
    auto time_now = std::chrono::steady_clock::now();
    if(frame_counter > host_finished_frame_counter)
    {
        timing_result& res = times.back();
        host_finished_frame_counter++;

        res.host_traces.push_back({
            std::chrono::duration_cast<std::chrono::duration<double>>(wait_start_time.time_since_epoch()).count() * 1e9 - host_reference_ns,
            std::chrono::duration_cast<std::chrono::duration<double>>(time_now - wait_start_time).count() * 1e9,
            res.host_traces.size() == 0 ? "CPU working" : "CPU waiting"
        });
    }
    frame_start_time = time_now;
    wait_start_time = time_now;
}

const tracing_record::timing_result* tracing_record::find_latest_finished_frame() const
{
    for(auto it = times.rbegin(); it != times.rend(); ++it)
    {
        if(it->frame_number < host_finished_frame_counter && it->frame_number < device_finished_frame_counter)
            return &*it;
    }
    return nullptr;
}

void tracing_record::print_simple_trace(const timing_result& res)
{
    TR_TIME("FRAME ", res.frame_number, ":");
    for(size_t i = 0; i < res.device_traces.size(); ++i)
    {
        const std::vector<trace_event>& times = res.device_traces[i];

        if(times.size() == 0)
            TR_TIME("\tDEVICE ", i, ": ");
        else
        {
            double delta_ns = times.back().start_ns + times.back().duration_ns - times.front().start_ns;
            TR_TIME("\tDEVICE ", i, ": ", delta_ns/1e6, " ms");
        }

        for(const trace_event& t: times)
        {
            TR_TIME("\t\t[", t.name, "] ", t.duration_ns/1e6, " ms");
        }
    }

    if(res.host_traces.size() == 0)
        TR_TIME("\tHOST: ");
    else
    {
        double delta_ns = res.host_traces.back().start_ns + res.host_traces.back().duration_ns - res.host_traces.front().start_ns;
        TR_TIME("\tHOST: ", delta_ns/1e6, " ms");
    }
    for(const trace_event& t: res.host_traces)
    {
        TR_TIME("\t\t[", t.name, "] ", t.duration_ns/1e6, " ms");
    }
}

void tracing_record::print_tef_trace(const timing_result& res)
{
    static bool first_call = true;
    if(first_call)
    {
        TR_TIME("[");
        first_call = false;
    }
    for(const trace_event& t: res.host_traces)
    {
        nlohmann::json output = {
            {"pid", "CPU"},
            {"tid", "CPU"},
            {"ts",int64_t(t.start_ns*1e-3)},
            {"dur",int64_t(t.duration_ns*1e-3)},
            {"ph", "X"},
            {"name", t.name},
            {"args", {"frame", res.frame_number}}
        };
        TR_TIME(output.dump(-1, '\t'), ",");
    }
    const auto& devices = ctx->get_devices();
    for(size_t i = 0; i < res.device_traces.size(); ++i)
    {
        const char* device_name = devices[i].props.deviceName;
        for(const trace_event& t: res.device_traces[i])
        {
            nlohmann::json output = {
                {"pid", "GPU"},
                {"tid", device_name + (" (" + std::to_string(i)+")")},
                {"ts",int64_t(t.start_ns*1e-3)},
                {"dur",int64_t(t.duration_ns*1e-3)},
                {"ph", "X"},
                {"name", t.name},
                {"args", {"frame", res.frame_number}}
            };
            TR_TIME(output.dump(-1, '\t'), ",");
        }
    }
}

}

