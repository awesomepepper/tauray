#include "log.hh"

#include <array>
#include <atomic>
#include <cstddef>
#include <iostream>
#include <mutex>
#include <regex>
#include <sstream>
#include <streambuf>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace
{

constexpr int thread_count = 8;
constexpr int messages_per_thread = 500;

class yielding_streambuf: public std::streambuf
{
public:
    std::string str() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return contents;
    }

protected:
    std::streamsize xsputn(
        const char* source,
        std::streamsize count
    ) override
    {
        for(std::streamsize i = 0; i < count; ++i)
        {
            append(source[i]);
            std::this_thread::yield();
        }
        return count;
    }

    int_type overflow(int_type value) override
    {
        if(!traits_type::eq_int_type(value, traits_type::eof()))
        {
            append(traits_type::to_char_type(value));
            std::this_thread::yield();
        }
        return traits_type::not_eof(value);
    }

    int sync() override
    {
        std::this_thread::yield();
        return 0;
    }

private:
    void append(char value)
    {
        std::lock_guard<std::mutex> lock(mutex);
        contents.push_back(value);
    }

    mutable std::mutex mutex;
    std::string contents;
};

std::string payload(const char* type, int thread, int message)
{
    return std::string("LOG_ATOMIC|") + type + "|" +
        std::to_string(thread) + "|" + std::to_string(message);
}

bool report_failure(const std::string& message)
{
    std::cerr << "log_atomicity_test: " << message << '\n';
    return false;
}

bool validate_output(const std::string& output)
{
    const std::regex line_pattern(
        R"(^(?:\[-?[0-9]+\.[0-9]{3}\]\([^\r\n]+:[0-9]+\) )?LOG_ATOMIC\|(GENERAL|TIMING)\|([0-7])\|([0-9]+)$)"
    );

    std::unordered_set<std::string> expected;
    expected.reserve(thread_count * messages_per_thread);
    for(int thread = 0; thread < thread_count; ++thread)
    {
        for(int message = 0; message < messages_per_thread; ++message)
        {
            const bool timing = (thread + message) % 2 != 0;
            expected.insert(payload(timing ? "TIMING" : "GENERAL", thread, message));
        }
    }

    std::unordered_set<std::string> actual;
    actual.reserve(expected.size());
    std::istringstream lines(output);
    std::string line;
    std::smatch match;
    std::size_t line_count = 0;
    while(std::getline(lines, line))
    {
        ++line_count;
        if(!std::regex_match(line, match, line_pattern))
            return report_failure("malformed or interleaved line: " + line);

        const std::string key = std::string("LOG_ATOMIC|") + match[1].str() +
            "|" + match[2].str() + "|" + match[3].str();
        if(!actual.insert(key).second)
            return report_failure("duplicate line: " + key);
    }

    if(output.empty() || output.back() != '\n')
        return report_failure("output does not end at a physical line boundary");
    if(line_count != expected.size())
    {
        return report_failure(
            "expected " + std::to_string(expected.size()) + " lines, got " +
            std::to_string(line_count)
        );
    }
    if(actual != expected)
        return report_failure("complete line set does not match expected messages");
    return true;
}

}

int main()
{
    yielding_streambuf buffer;
    std::ostream output(&buffer);

    const auto general = static_cast<uint32_t>(tr::log_type::GENERAL);
    const auto timing = static_cast<uint32_t>(tr::log_type::TIMING);
    tr::enabled_log_types[general] = true;
    tr::enabled_log_types[timing] = true;
    tr::log_output_streams[general] = &output;
    tr::log_output_streams[timing] = &output;

    std::atomic<int> ready{0};
    std::atomic<bool> start{false};
    std::array<std::thread, thread_count> threads;
    for(int thread = 0; thread < thread_count; ++thread)
    {
        threads[thread] = std::thread([thread, &ready, &start]() {
            ready.fetch_add(1, std::memory_order_release);
            while(!start.load(std::memory_order_acquire))
                std::this_thread::yield();

            for(int message = 0; message < messages_per_thread; ++message)
            {
                const bool timing = (thread + message) % 2 != 0;
                const std::string text = payload(
                    timing ? "TIMING" : "GENERAL",
                    thread,
                    message
                );
                if(timing)
                    TR_TIME(text);
                else
                    TR_LOG(text);
            }
        });
    }

    while(ready.load(std::memory_order_acquire) != thread_count)
        std::this_thread::yield();
    start.store(true, std::memory_order_release);

    for(std::thread& thread: threads)
        thread.join();

    if(!validate_output(buffer.str()))
        return 1;

    std::cout << "log atomicity test passed ("
        << thread_count * messages_per_thread << " lines)\n";
    return 0;
}
