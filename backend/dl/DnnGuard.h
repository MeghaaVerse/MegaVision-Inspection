#pragma once
// ============================================================================
// VisionInspectionWizard: open a model with OpenCV dnn without risking the
// program.
// ----------------------------------------------------------------------------
// OpenCV's ONNX importer does not always reject a graph it cannot handle: on
// the Qualviz anomaly model (256_1_anmly_anomaly_t2_color.onnx) OpenCV 4.10's
// readNetFromONNX dies with SIGSEGV inside libopencv_dnn. A crash cannot be
// caught, and vizbot's anomaly and classification loaders open every model
// with OpenCV dnn whatever engine was chosen (it is one of the candidates they
// time), so that model would take the whole program down on its first part.
//
// readNetFromONNXGuarded() first lets a forked child open the same bytes. Only
// if the child comes back cleanly is the model opened here; otherwise it
// throws, which the plugins already handle as "OpenCV dnn cannot load this
// model" -- the engine drops out and ONNX Runtime runs it. The verdict is kept
// per model, so the check costs one fork per model, not per part.
// ============================================================================

#include <opencv2/dnn.hpp>

#include <csignal>
#include <cstddef>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace dl_dnn_guard {

// The argument that starts this program as the dnn checker (see main.cpp).
constexpr const char* kCheckArg = "--viw-dnn-check";

/*
 * The checker's side: started as `<this program> --viw-dnn-check`, it reads the
 * model bytes from stdin, opens them with OpenCV dnn and exits 0 if that
 * worked. main() calls this before anything else is set up.
 */
inline int checkerMain()
{
    std::vector<char> bytes;
    char buf[1 << 16];
    for (;;) {
        const ssize_t n = ::read(0, buf, sizeof buf);
        if (n > 0) bytes.insert(bytes.end(), buf, buf + n);
        else if (n == 0) break;
        else if (errno != EINTR) return 3;
    }
    alarm(120);   // an importer that hangs counts as failing
    try {
        return cv::dnn::readNetFromONNX(bytes.data(), bytes.size()).empty() ? 1 : 0;
    } catch (...) {
        return 1;
    }
}

/*
 * The check, in a FRESH process. It used to fork() this process and open the
 * model in the child. In a program that already runs threads (Qt, CUDA, ONNX
 * Runtime, TBB) a forked child inherits locks those threads held at that moment
 * and never released; the child then waited forever on one (futex), and this
 * process waited for the child -- the Tools page stuck on "loading" with the
 * busy cursor for the 300 s alarm. exec() of this same program starts from a
 * clean state. The bytes go through a pipe, so a de-obfuscated model never
 * touches the disk. Returns "" when dnn can open the model, else why not.
 */
inline std::string checkInFreshProcess(const char* data, std::size_t size)
{
    int pipefd[2];
    if (pipe2(pipefd, O_CLOEXEC) != 0)
        return std::string();   // cannot check: behave as vizbot does
    const pid_t pid = fork();
    if (pid == 0) {
        // Only async-signal-safe calls between fork and exec.
        dup2(pipefd[0], 0);   // dup2 clears O_CLOEXEC on fd 0
        execl("/proc/self/exe", "viw-dnn-check", kCheckArg, static_cast<char*>(nullptr));
        _exit(127);
    }
    close(pipefd[0]);
    if (pid < 0) {
        close(pipefd[1]);
        return std::string();
    }
    // Feed the bytes; a checker that died early just ends the write (EPIPE).
    sigset_t pipeSig, oldMask;
    sigemptyset(&pipeSig);
    sigaddset(&pipeSig, SIGPIPE);
    pthread_sigmask(SIG_BLOCK, &pipeSig, &oldMask);
    std::size_t sent = 0;
    while (sent < size) {
        const ssize_t n = ::write(pipefd[1], data + sent, size - sent);
        if (n > 0) sent += std::size_t(n);
        else if (n < 0 && errno == EINTR) continue;
        else break;
    }
    close(pipefd[1]);
    // Swallow the SIGPIPE a failed write left pending, then restore the mask.
    struct timespec zero = {0, 0};
    while (sigtimedwait(&pipeSig, nullptr, &zero) > 0) {}
    pthread_sigmask(SIG_SETMASK, &oldMask, nullptr);

    // Wait, but never for ever: 150 s, then the checker is stopped.
    int status = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(150);
    for (;;) {
        const pid_t r = waitpid(pid, &status, WNOHANG);
        if (r == pid) break;
        if (r < 0 && errno != EINTR)
            return "OpenCV dnn could not be checked on this model";
        if (std::chrono::steady_clock::now() > deadline) {
            kill(pid, SIGKILL);
            waitpid(pid, &status, 0);
            return "OpenCV dnn took too long to open this model, so it is not used for it";
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    if (WIFSIGNALED(status))
        return std::string("OpenCV dnn crashed opening this model (signal ") +
               std::to_string(WTERMSIG(status)) + "), so it is not used for it";
    if (WEXITSTATUS(status) == 127)
        return std::string();   // the checker could not be started: behave as vizbot does
    if (WEXITSTATUS(status) != 0)
        return "OpenCV dnn cannot load this model";
    return std::string();
}

inline cv::dnn::Net readNetFromONNXGuarded(const char* data, std::size_t size)
{
    static std::mutex m;
    static std::map<std::size_t, std::string> verdicts;   // model hash -> "" ok, else why not
    const std::size_t key = std::hash<std::string_view>{}(std::string_view(data, size));
    std::string why;
    {
        std::lock_guard<std::mutex> lock(m);
        auto it = verdicts.find(key);
        if (it == verdicts.end())
            it = verdicts.emplace(key, checkInFreshProcess(data, size)).first;
        why = it->second;
    }
    if (!why.empty())
        throw std::runtime_error(why);
    return cv::dnn::readNetFromONNX(data, size);
}

} // namespace dl_dnn_guard
